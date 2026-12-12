import { describe, expect, it } from "vitest";

import { BUSY_BLOCK, NO_VECTORS, PIPELINE_BLOCK, availability, availabilityLabel, composerBlock, type StatusRead } from "./availability";

const A = { run_id: "aaaaaaaa-0000-0000-0000-000000000000", paper_sha256: "a".repeat(64) };
const B = { run_id: "bbbbbbbb-0000-0000-0000-000000000000", paper_sha256: "b".repeat(64) };
const ready = (paper: typeof A | null, busy = false): StatusRead => ({ phase: "ready", status: { paper, busy } });
const base = { identity: A, retrieval: true as boolean | undefined, pipelineRunning: false };

describe("availability", () => {
  it("is active only when the server's active paper is the selected run", () => {
    expect(availability({ ...base, read: ready(A) })).toEqual({ kind: "active" });
    expect(availability({ ...base, read: ready(B) })).toMatchObject({ kind: "inactive", other: B, canActivate: true });
    expect(availability({ ...base, read: ready(null) })).toMatchObject({ kind: "inactive", other: null });
  });

  it("does not treat the same run_id with another hash as active", () => {
    expect(availability({ ...base, read: ready({ ...A, paper_sha256: "c".repeat(64) }) }).kind).toBe("inactive");
  });

  it("explains missing saved vectors and forbids activation", () => {
    const state = availability({ ...base, retrieval: false, read: ready(null) });
    expect(state).toMatchObject({ kind: "inactive", canActivate: false, blockReason: NO_VECTORS });
    expect(composerBlock(state, false)).toBe(NO_VECTORS);
  });

  it("treats unknown capabilities as activatable (the server decides)", () => {
    expect(availability({ ...base, retrieval: undefined, read: ready(null) })).toMatchObject({ canActivate: true });
  });

  it("is blocked while a pipeline runs, even if chat was active", () => {
    expect(availability({ ...base, pipelineRunning: true, read: ready(A) })).toEqual({ kind: "blocked", reason: PIPELINE_BLOCK });
  });

  it("reports busy, checking, unknown and no paper", () => {
    expect(availability({ ...base, read: ready(null, true) })).toEqual({ kind: "busy", reason: BUSY_BLOCK });
    expect(availability({ ...base, read: { phase: "loading" } }).kind).toBe("checking");
    expect(availability({ ...base, read: { phase: "error", error: new Error("x") } }).kind).toBe("unknown");
    expect(availability({ ...base, identity: null, read: ready(A) }).kind).toBe("none");
  });
});

describe("composerBlock", () => {
  it("accepts questions only when active and not waiting", () => {
    expect(composerBlock({ kind: "active" }, false)).toBeNull();
    expect(composerBlock({ kind: "active" }, true)).toMatch(/waiting/i);
  });

  it("gives a reason for every other state", () => {
    const states = [
      { kind: "none" },
      { kind: "checking" },
      { kind: "blocked", reason: "r" },
      { kind: "busy", reason: "r" },
      { kind: "unknown", error: null },
      { kind: "inactive", canActivate: true, blockReason: null, other: null },
    ] as const;
    for (const state of states) {
      expect(composerBlock(state, false), state.kind).toBeTruthy();
      expect(availabilityLabel(state), state.kind).toBeTruthy();
    }
  });
});
