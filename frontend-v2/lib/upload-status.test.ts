import { describe, expect, it } from "vitest";

import { ApiError } from "./api";
import { fetchLiveIdentity, fetchPipelineRunning } from "./upload-status";

const fail = async <T>(): Promise<T> => {
  throw new ApiError("down", 0);
};

describe("fetchPipelineRunning", () => {
  it("reads the running flag", async () => {
    expect(await fetchPipelineRunning(async <T,>() => ({ running: true, progress: null }) as T)).toBe(true);
    expect(await fetchPipelineRunning(async <T,>() => ({ running: false }) as T)).toBe(false);
  });

  it("answers null, not false, when the server cannot be asked or answers nonsense", async () => {
    expect(await fetchPipelineRunning(fail)).toBeNull();
    expect(await fetchPipelineRunning(async <T,>() => ({}) as T)).toBeNull();
    expect(await fetchPipelineRunning(async <T,>() => ({ running: "yes" }) as T)).toBeNull();
  });
});

describe("fetchLiveIdentity", () => {
  const paper = { run_id: "r1", paper_sha256: "a".repeat(64), status: "complete" };

  it("returns the identity of a complete live run", async () => {
    expect(await fetchLiveIdentity(async <T,>() => ({ paper }) as T)).toEqual({
      run_id: "r1",
      paper_sha256: "a".repeat(64),
    });
  });

  it("returns null while the run is still going, absent or the request fails", async () => {
    expect(await fetchLiveIdentity(async <T,>() => ({ paper: { ...paper, status: "running" } }) as T)).toBeNull();
    expect(await fetchLiveIdentity(async <T,>() => ({ paper: null }) as T)).toBeNull();
    expect(await fetchLiveIdentity(fail)).toBeNull();
  });
});
