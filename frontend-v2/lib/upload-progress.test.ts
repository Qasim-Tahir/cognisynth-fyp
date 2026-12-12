import { describe, expect, it } from "vitest";

import type { PipelineRun } from "@/hooks/use-pipeline-progress";

import type { UploadFailure } from "./upload-controller";
import { mergeFailure } from "./upload-progress";

function makeRun(status: PipelineRun["status"]): PipelineRun {
  return {
    id: 1,
    file: "paper.pdf",
    status,
    startedAt: 0,
    finishedAt: null,
    stages: [
      { id: "enrich", label: "Enrichment", status: "done", startedAt: 0, finishedAt: 1 },
      { id: "graph", label: "Graph", status: "running", startedAt: 1, finishedAt: null },
      { id: "summarize", label: "Summary", status: "pending", startedAt: null, finishedAt: null },
    ],
    step: null,
    waits: { count: 0, seconds: 0, last: null },
    warnings: [],
    error: null,
    serverNow: 0,
  };
}

const failure: UploadFailure = { message: 'The "Graph" stage failed.', stage: "graph", detail: "boom", status: 500 };

describe("mergeFailure", () => {
  it("marks a still-running stream as failed and the failed stage with it", () => {
    const merged = mergeFailure(makeRun("running"), failure);
    expect(merged?.status).toBe("failed");
    expect(merged?.error).toEqual({ stage: "graph", message: failure.message, detail: "boom" });
    expect(merged?.stages.map((stage) => stage.status)).toEqual(["done", "failed", "pending"]);
  });

  it("leaves the stream alone once it has its own final state, or when nothing failed", () => {
    const failed = makeRun("failed");
    expect(mergeFailure(failed, failure)).toBe(failed);
    const running = makeRun("running");
    expect(mergeFailure(running, null)).toBe(running);
    expect(mergeFailure(null, failure)).toBeNull();
  });

  it("never overlays a dropped connection (status 0): the stream alone decides", () => {
    const running = makeRun("running");
    expect(mergeFailure(running, { ...failure, status: 0, stage: null })).toBe(running);
    const done = makeRun("done");
    expect(mergeFailure(done, { ...failure, status: 0, stage: null })).toBe(done);
  });

  it("does not touch stages when the failure names no stage", () => {
    const merged = mergeFailure(makeRun("running"), { ...failure, stage: null });
    expect(merged?.stages.map((stage) => stage.status)).toEqual(["done", "running", "pending"]);
  });
});
