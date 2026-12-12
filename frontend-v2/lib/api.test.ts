import { afterEach, describe, expect, it, vi } from "vitest";

import { API_BASE_URL, ApiError, apiUrl, describeError, errorFromBody, fetchJson, postJson, withIdentityBody } from "./api";

const identity = { run_id: "11111111-2222-3333-4444-555555555555", paper_sha256: "a".repeat(64) };

afterEach(() => vi.unstubAllGlobals());

function respond(status: number, body: string) {
  const fetchMock = vi.fn(async () => new Response(body, { status }));
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

describe("apiUrl", () => {
  it("prefixes the base URL", () => {
    expect(apiUrl("/api/runs")).toBe(`${API_BASE_URL}/api/runs`);
    expect(apiUrl("api/runs")).toBe(`${API_BASE_URL}/api/runs`);
  });

  it("pins the run identity and keeps existing query parameters", () => {
    const url = new URL(apiUrl("/api/results-table?format=csv", identity));
    expect(url.searchParams.get("format")).toBe("csv");
    expect(url.searchParams.get("runId")).toBe(identity.run_id);
    expect(url.searchParams.get("paperSha256")).toBe(identity.paper_sha256);
  });
});

describe("errorFromBody", () => {
  it("carries the pipeline's error, stage and detail", () => {
    const error = errorFromBody(500, { error: 'The "graph" stage failed.', stage: "graph", detail: "Neo4j down" });
    expect(error).toBeInstanceOf(ApiError);
    expect(error.message).toBe('The "graph" stage failed.');
    expect(error.status).toBe(500);
    expect(error.stage).toBe("graph");
    expect(error.detail).toBe("Neo4j down");
  });

  it("falls back to the status for bodies without an error", () => {
    expect(errorFromBody(502, "<html>Bad gateway</html>").message).toBe("The server answered HTTP 502.");
    expect(errorFromBody(404, null, "Not saved.").message).toBe("Not saved.");
    expect(errorFromBody(409, { error: "" }).message).toBe("The server answered HTTP 409.");
  });
});

describe("fetchJson", () => {
  it("returns the parsed body on success", async () => {
    respond(200, JSON.stringify({ runs: [] }));
    await expect(fetchJson("/api/runs")).resolves.toEqual({ runs: [] });
  });

  it("throws ApiError with the server's message and status", async () => {
    respond(404, JSON.stringify({ error: "Chunk unavailable in this run." }));
    const error = await fetchJson("/api/chunk/chunk_00001", { identity }).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).status).toBe(404);
    expect((error as ApiError).message).toBe("Chunk unavailable in this run.");
  });

  it("reports an unreachable server as status 0", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(new TypeError("fetch failed"))));
    const error = (await fetchJson("/api/runs").catch((e: unknown) => e)) as ApiError;
    expect(error.unreachable).toBe(true);
    expect(error.message).toContain(API_BASE_URL);
  });

  it("puts the identity in the query string", async () => {
    const fetchMock = respond(200, "{}");
    await fetchJson("/api/figures", { identity });
    const url = new URL(String((fetchMock.mock.calls[0] as unknown[] | undefined)?.[0]));
    expect(url.searchParams.get("runId")).toBe(identity.run_id);
  });
});

describe("postJson", () => {
  it("merges the identity into the JSON body", async () => {
    const fetchMock = vi.fn<typeof fetch>(async () => new Response("{}", { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    await postJson("/api/chat", { message: "hi" }, { identity, headers: new Headers({ "X-Test": "1" }) });
    const init = fetchMock.mock.calls[0]?.[1] as RequestInit;
    expect(init.method).toBe("POST");
    expect(new Headers(init.headers).get("Content-Type")).toBe("application/json");
    expect(new Headers(init.headers).get("X-Test")).toBe("1");
    expect(JSON.parse(String(init.body))).toEqual({
      message: "hi",
      runId: identity.run_id,
      paperSha256: identity.paper_sha256,
    });
  });
});

describe("withIdentityBody", () => {
  it("merges only into JSON objects and leaves every other body alone", () => {
    expect(JSON.parse(String(withIdentityBody(' {"message":"hi"}', identity)))).toMatchObject({
      message: "hi",
      runId: identity.run_id,
    });
    expect(withIdentityBody("[1,2]", identity)).toBe("[1,2]");
    expect(withIdentityBody("{not json", identity)).toBe("{not json");
    expect(withIdentityBody("plain", identity)).toBe("plain");
    expect(withIdentityBody(undefined, identity)).toBeUndefined();
  });
});

describe("describeError", () => {
  it("gives a message for anything thrown", () => {
    expect(describeError(new ApiError("x", 500))).toBe("x");
    expect(describeError(new Error("y"))).toBe("y");
    expect(describeError("z")).toBe("Something went wrong.");
  });
});
