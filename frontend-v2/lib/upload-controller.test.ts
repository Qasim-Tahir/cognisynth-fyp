import { afterEach, describe, expect, it, vi } from "vitest";

import { BUSY_MESSAGE, UploadController, isOpened, type UploadDeps } from "./upload-controller";

const identity = { run_id: "11111111-2222-3333-4444-555555555555", paper_sha256: "a".repeat(64) };
const pdf = () => new File(["%PDF-1.7 test"], "paper.pdf", { type: "application/pdf" });

afterEach(() => vi.unstubAllGlobals());

/** A store's `runUrl` for a ready paper, as `PaperStore.runUrl` builds it. */
const readyUrl = (ready: { run_id: string; paper_sha256: string } | null) => (path: string) =>
  ready ? `http://api.test${path}?runId=${ready.run_id}&paperSha256=${ready.paper_sha256}` : null;

function deps(overrides: Partial<UploadDeps> = {}) {
  const calls: string[] = [];
  const value: UploadDeps = {
    select: vi.fn(async () => void calls.push("select")),
    setPipelineRunning: vi.fn((running: boolean) => void calls.push(`running:${running}`)),
    runUrl: readyUrl(identity),
    probe: vi.fn(async () => true as boolean | null),
    ...overrides,
  };
  return { value, calls };
}

function stubFetch(status: number, body: unknown) {
  const fetchMock = vi.fn<(url: string, init?: RequestInit) => Promise<Response>>(
    async () => new Response(JSON.stringify(body), { status }),
  );
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

describe("UploadController", () => {
  it("posts the PDF as multipart field `pdf`", async () => {
    const fetchMock = stubFetch(200, { paper: identity, markdown: "", summary: "" });
    await new UploadController().start(pdf(), deps().value);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toContain("/api/process-pdf");
    expect(init?.method).toBe("POST");
    expect((init?.body as FormData).get("pdf")).toBeInstanceOf(File);
  });

  it("selects the new run, then reports done", async () => {
    stubFetch(200, { paper: identity, markdown: "m", summary: "s", graph_built: true });
    const controller = new UploadController();
    const { value, calls } = deps();
    const phases: string[] = [];
    controller.subscribe(() => phases.push(controller.getState().phase));

    expect(await controller.start(pdf(), value)).toBe("done");
    expect(value.select).toHaveBeenCalledWith(identity);
    expect(calls).toEqual(["running:true", "running:false", "select"]);
    expect(phases).toEqual(["uploading", "done"]);
    expect(controller.getState()).toMatchObject({ phase: "done", result: identity, error: null, fileName: "paper.pdf" });
  });

  it("v1 response (no paper): done with no result; selects nothing and does not refresh", async () => {
    stubFetch(200, { markdown: "m", summary: "s", paper: null });
    const controller = new UploadController();
    const { value, calls } = deps();
    await controller.start(pdf(), value);
    expect(value.select).not.toHaveBeenCalled();
    expect(calls).toEqual(["running:true", "running:false"]); // no select, no refresh
    expect(controller.getState()).toMatchObject({ phase: "done", result: null, selectFailed: false });
  });

  it("flags selectFailed when the store is not showing the uploaded run after select", async () => {
    stubFetch(200, { paper: identity });
    const notReady = new UploadController();
    await notReady.start(pdf(), deps({ runUrl: readyUrl(null) }).value);
    expect(notReady.getState()).toMatchObject({ phase: "done", result: identity, selectFailed: true });

    const other = new UploadController();
    await other.start(pdf(), deps({ runUrl: readyUrl({ run_id: "other", paper_sha256: identity.paper_sha256 }) }).value);
    expect(other.getState().selectFailed).toBe(true);

    const ok = new UploadController();
    await ok.start(pdf(), deps().value);
    expect(ok.getState().selectFailed).toBe(false);
  });

  it("keeps {error, stage, detail} on a failed stage and clears the running flag", async () => {
    stubFetch(500, { error: 'The "graph construction" stage failed.', stage: "graph", detail: "Traceback...\nNeo4jError" });
    const controller = new UploadController();
    const { value, calls } = deps();

    expect(await controller.start(pdf(), value)).toBe("failed");
    expect(value.select).not.toHaveBeenCalled();
    expect(calls).toEqual(["running:true", "running:false"]);
    expect(controller.getState().error).toEqual({
      message: 'The "graph construction" stage failed.',
      stage: "graph",
      detail: "Traceback...\nNeo4jError",
      status: 500,
    });
  });

  it("reports a rejected file (no stage) with the server's message", async () => {
    stubFetch(415, { error: "This file is not a PDF (no %PDF- signature)." });
    const controller = new UploadController();
    await controller.start(pdf(), deps().value);
    expect(controller.getState()).toMatchObject({
      phase: "failed",
      error: { message: "This file is not a PDF (no %PDF- signature).", stage: null, status: 415 },
    });
  });

  describe("a dropped connection (status 0)", () => {
    const drop = () => vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(new TypeError("Failed to fetch"))));

    it("goes to `lost`, not `failed`, while the server still reports a run", async () => {
      drop();
      const controller = new UploadController();
      const { value, calls } = deps({ probe: vi.fn(async () => true as boolean | null) });
      expect(await controller.start(pdf(), value)).toBe("lost");
      expect(calls).toEqual(["running:true", "running:true"]);
      expect(controller.getState()).toMatchObject({ phase: "lost", error: { status: 0 } });
    });

    it("goes to `lost` when the probe itself cannot be answered (null or throws)", async () => {
      drop();
      const nullProbe = new UploadController();
      expect(await nullProbe.start(pdf(), deps({ probe: async () => null }).value)).toBe("lost");
      const throwing = new UploadController();
      const probe = async (): Promise<boolean | null> => {
        throw new Error("boom");
      };
      expect(await throwing.start(pdf(), deps({ probe }).value)).toBe("lost");
    });

    it("fails only when the probe answers running:false", async () => {
      drop();
      const controller = new UploadController();
      const { value, calls } = deps({ probe: async () => false });
      expect(await controller.start(pdf(), value)).toBe("failed");
      expect(calls).toEqual(["running:true", "running:false"]);
      expect(controller.getState()).toMatchObject({ phase: "failed", error: { status: 0 } });
    });
  });

  it("treats 429 as busy when the server is running something: flag stays on, nothing selected", async () => {
    stubFetch(429, { error: "Pipeline already running. Please wait for the current job to finish." });
    const controller = new UploadController();
    const { value, calls } = deps({ probe: async () => true });

    expect(await controller.start(pdf(), value)).toBe("busy");
    expect(calls).toEqual(["running:true", "running:true"]);
    expect(value.select).not.toHaveBeenCalled();
    expect(controller.getState()).toMatchObject({ phase: "busy", error: { status: 429 } });
  });

  it("treats 429 with an idle pipeline as a busy server: failed with a retry message, not attached", async () => {
    stubFetch(429, { error: "Pipeline already running. Please wait for the current job to finish." });
    const controller = new UploadController();
    const { value, calls } = deps({ probe: async () => false });

    expect(await controller.start(pdf(), value)).toBe("failed");
    expect(calls).toEqual(["running:true", "running:false"]);
    expect(controller.getState()).toMatchObject({
      phase: "failed",
      error: { status: 429, message: BUSY_MESSAGE },
    });
  });

  it("attaches on 429 when the probe cannot be answered", async () => {
    stubFetch(429, { error: "busy" });
    const controller = new UploadController();
    expect(await controller.start(pdf(), deps({ probe: async () => null }).value)).toBe("busy");
  });

  it("refuses a second start while one is running", async () => {
    let finish: (res: Response) => void = () => {};
    const fetchMock = vi.fn(() => new Promise<Response>((resolve) => (finish = resolve)));
    vi.stubGlobal("fetch", fetchMock);
    const controller = new UploadController();
    const first = deps();
    const second = deps();

    const running = controller.start(pdf(), first.value);
    expect(controller.getState().phase).toBe("uploading");
    expect(await controller.start(pdf(), second.value)).toBe("refused");
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(second.value.setPipelineRunning).not.toHaveBeenCalled();
    controller.reset(); // does nothing while uploading
    expect(controller.getState().phase).toBe("uploading");

    finish(new Response(JSON.stringify({ paper: identity }), { status: 200 }));
    expect(await running).toBe("done");
  });

  it("outlives its subscribers: finishing after the page unsubscribed still selects the run", async () => {
    let finish: (res: Response) => void = () => {};
    vi.stubGlobal("fetch", vi.fn(() => new Promise<Response>((resolve) => (finish = resolve))));
    const controller = new UploadController();
    const { value } = deps();
    const listener = vi.fn();
    const unsubscribe = controller.subscribe(listener);

    const running = controller.start(pdf(), value);
    unsubscribe(); // the user left /upload
    finish(new Response(JSON.stringify({ paper: identity }), { status: 200 }));
    await running;

    expect(value.select).toHaveBeenCalledWith(identity);
    expect(controller.getState().phase).toBe("done");
  });

  it("allows a new upload after a failure, and reset returns to idle", async () => {
    stubFetch(500, { error: "boom", stage: "enrich", detail: "" });
    const controller = new UploadController();
    await controller.start(pdf(), deps().value);
    expect(controller.getState().phase).toBe("failed");

    stubFetch(200, { paper: identity });
    expect(await controller.start(pdf(), deps().value)).toBe("done");
    expect(controller.getState().error).toBeNull();

    controller.reset();
    expect(controller.getState()).toMatchObject({ phase: "idle", fileName: null });
  });
});

describe("isOpened", () => {
  it("is true only when the store is ready on exactly this run", () => {
    expect(isOpened(identity, readyUrl(identity))).toBe(true);
    expect(isOpened(identity, readyUrl(null))).toBe(false);
    expect(isOpened(identity, readyUrl({ ...identity, run_id: "other" }))).toBe(false);
    expect(isOpened(identity, readyUrl({ ...identity, paper_sha256: "b".repeat(64) }))).toBe(false);
    expect(isOpened(identity, () => "not a url")).toBe(false);
  });

  it("has nothing to check without a store", () => {
    expect(isOpened(identity)).toBe(true);
  });
});
