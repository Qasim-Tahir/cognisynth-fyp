import { describe, expect, it } from "vitest";

import { INITIAL_POLL, UNREACHABLE_AFTER, applyPoll, attachOutcome, pollUnreachable, shouldPoll } from "./upload-attach";

describe("applyPoll", () => {
  it("ignores an unanswered poll: the last answer stands, only the miss count grows", () => {
    let state = applyPoll(INITIAL_POLL, null);
    expect(state).toEqual({ running: true, misses: 1 });
    state = applyPoll(state, null);
    expect(state).toEqual({ running: true, misses: 2 });
    expect(pollUnreachable(state)).toBe(false);
    state = applyPoll(state, null);
    expect(state.running).toBe(true);
    expect(pollUnreachable(state)).toBe(state.misses >= UNREACHABLE_AFTER);
    expect(pollUnreachable(state)).toBe(true);
  });

  it("takes a real answer and clears the misses", () => {
    const missed = applyPoll(applyPoll(INITIAL_POLL, null), null);
    expect(applyPoll(missed, true)).toEqual({ running: true, misses: 0 });
    expect(applyPoll(missed, false)).toEqual({ running: false, misses: 0 });
  });
});

describe("attachOutcome", () => {
  it("is `done` only when the stream says done, whatever the poll says", () => {
    expect(attachOutcome("done", true)).toBe("done");
    expect(attachOutcome("done", false)).toBe("done");
  });

  it("never turns a stopped server into `done`: a still-running or missing stream is `unknown`", () => {
    expect(attachOutcome("running", false)).toBe("unknown");
    expect(attachOutcome(undefined, false)).toBe("unknown");
  });

  it("follows while the server reports a run, and reports a stream failure", () => {
    expect(attachOutcome("running", true)).toBe("following");
    expect(attachOutcome(undefined, true)).toBe("following");
    expect(attachOutcome("failed", true)).toBe("failed");
    expect(attachOutcome("failed", false)).toBe("failed");
  });
});

describe("shouldPoll", () => {
  it("polls only while attached, the server is believed running and the stream has not ended", () => {
    expect(shouldPoll(true, "running", true)).toBe(true);
    expect(shouldPoll(true, undefined, true)).toBe(true);
    expect(shouldPoll(false, "running", true)).toBe(false);
    expect(shouldPoll(true, "running", false)).toBe(false);
  });

  it("stops once a terminal stream status has been seen", () => {
    expect(shouldPoll(true, "done", true)).toBe(false);
    expect(shouldPoll(true, "failed", true)).toBe(false);
  });
});
