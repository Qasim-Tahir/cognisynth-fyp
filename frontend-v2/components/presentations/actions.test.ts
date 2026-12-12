import { describe, expect, it, vi } from "vitest";

import { ApiError, withIdentityBody } from "@/lib/api";

import { PresentationError, downloadPath, generateDeck, loadProfile, loadVersion, type FetchRun } from "./actions";
import { WRONG_PAPER_MESSAGE } from "./model";
import { IDENTITY, rawDeck, rawVersion } from "./test-fixtures";

/** A stub `fetchRun` that records calls and answers from a table keyed by "METHOD path". */
function stub(routes: Record<string, unknown>) {
  const calls: Array<{ key: string; init?: RequestInit }> = [];
  const fetchRun = vi.fn(async (path: string, init?: RequestInit) => {
    const key = `${init?.method ?? "GET"} ${path}`;
    calls.push({ key, init });
    if (!(key in routes)) throw new ApiError(`unexpected ${key}`, 404);
    const answer = routes[key];
    if (answer instanceof Error) throw answer;
    return answer;
  }) as unknown as FetchRun;
  return { fetchRun, calls };
}

describe("loadProfile (GET only)", () => {
  it("reads the saved listing of a profile", async () => {
    const { fetchRun, calls } = stub({
      "GET /api/presentations?profile=short": { versions: [rawVersion("v1", "short")], result: rawDeck() },
    });
    const listing = await loadProfile(fetchRun, IDENTITY, "short");
    expect(listing.result?.version).toBe("v1");
    expect(calls.map((c) => c.key)).toEqual(["GET /api/presentations?profile=short"]);
  });

  it("rejects a deck from another paper", async () => {
    const { fetchRun } = stub({
      "GET /api/presentations?profile=short": { versions: [], result: rawDeck({ paper_sha256: "sha-other" }) },
    });
    await expect(loadProfile(fetchRun, IDENTITY, "short")).rejects.toThrow(WRONG_PAPER_MESSAGE);
  });

  it("rejects an answer that is not a listing", async () => {
    const { fetchRun } = stub({ "GET /api/presentations?profile=short": { nope: true } });
    await expect(loadProfile(fetchRun, IDENTITY, "short")).rejects.toBeInstanceOf(PresentationError);
  });

  it("passes server errors through", async () => {
    const { fetchRun } = stub({ "GET /api/presentations?profile=standard": new ApiError("boom", 409) });
    await expect(loadProfile(fetchRun, IDENTITY, "standard")).rejects.toMatchObject({ status: 409, message: "boom" });
  });
});

describe("loadVersion", () => {
  it("encodes the version and checks the identity", async () => {
    const { fetchRun, calls } = stub({ "GET /api/presentations/a%2Fb": rawDeck({ version: "a/b" }) });
    expect((await loadVersion(fetchRun, IDENTITY, "a/b")).version).toBe("a/b");
    expect(calls).toHaveLength(1);
    const wrong = stub({ "GET /api/presentations/v9": rawDeck({ run_id: "run-b" }) });
    await expect(loadVersion(wrong.fetchRun, IDENTITY, "v9")).rejects.toThrow(WRONG_PAPER_MESSAGE);
  });
});

describe("generateDeck (stubbed: never reaches a server)", () => {
  const routes = {
    "POST /api/presentations": rawDeck({ version: "new", profile: "standard" }),
    "GET /api/presentations": { versions: [rawVersion("new", "standard"), rawVersion("old", "standard")] },
  };

  it("POSTs the profile as a JSON body, then re-reads the saved versions", async () => {
    const { fetchRun, calls } = stub(routes);
    const generated = await generateDeck(fetchRun, IDENTITY, "standard", true);
    expect(generated.result.version).toBe("new");
    expect(generated.versions?.map((v) => v.version)).toEqual(["new", "old"]);
    expect(calls.map((c) => c.key)).toEqual(["POST /api/presentations", "GET /api/presentations"]);
    const post = calls[0].init;
    expect(new Headers(post?.headers).get("Content-Type")).toBe("application/json");
    expect(JSON.parse(String(post?.body))).toEqual({ profile: "standard", regenerate: true });
  });

  it("sends regenerate:false for the first Generate, and lib/api merges the identity into that body", async () => {
    const { fetchRun, calls } = stub(routes);
    await generateDeck(fetchRun, IDENTITY, "short", false);
    const body = String(calls[0].init?.body);
    expect(JSON.parse(body)).toEqual({ profile: "short", regenerate: false });
    const merged = JSON.parse(String(withIdentityBody(body, IDENTITY)));
    expect(merged).toEqual({ profile: "short", regenerate: false, runId: "run-a", paperSha256: "sha-a" });
  });

  it("keeps the deck when only the version list cannot be re-read", async () => {
    const { fetchRun } = stub({ "POST /api/presentations": rawDeck({ version: "new" }), "GET /api/presentations": new ApiError("down", 0) });
    const generated = await generateDeck(fetchRun, IDENTITY, "short", false);
    expect(generated.result.version).toBe("new");
    expect(generated.versions).toBeNull();
  });

  it("does not show a generated deck that belongs to another paper", async () => {
    const { fetchRun, calls } = stub({ "POST /api/presentations": rawDeck({ run_id: "run-b" }) });
    await expect(generateDeck(fetchRun, IDENTITY, "short", false)).rejects.toThrow(WRONG_PAPER_MESSAGE);
    expect(calls).toHaveLength(1);
  });

  it("surfaces the server's message when generation fails", async () => {
    const { fetchRun } = stub({ "POST /api/presentations": new ApiError("A paper is being processed. Wait until it completes.", 409) });
    await expect(generateDeck(fetchRun, IDENTITY, "short", true)).rejects.toMatchObject({
      status: 409,
      message: "A paper is being processed. Wait until it completes.",
    });
  });
});

describe("downloadPath", () => {
  it("names the saved version's download route", () => {
    expect(downloadPath("4dd5-2026")).toBe("/api/presentations/4dd5-2026/download");
    expect(downloadPath("a/b")).toBe("/api/presentations/a%2Fb/download");
  });
});
