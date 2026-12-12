import { afterEach, describe, expect, it, vi } from "vitest";

import { fetchChunk } from "./chunks";

const A = { run_id: "aaaaaaaa-0000-0000-0000-000000000000", paper_sha256: "a".repeat(64) };
const B = { run_id: "bbbbbbbb-0000-0000-0000-000000000000", paper_sha256: "b".repeat(64) };

afterEach(() => vi.unstubAllGlobals());

function serve(textFor: (url: URL) => string, status = 200) {
  const fetchMock = vi.fn(async (input: unknown) => {
    const url = new URL(String(input));
    return new Response(JSON.stringify(status === 200 ? { id: "chunk_00001", text: textFor(url), pages: [3, 4], section: "Results", type: "text" } : { error: "gone" }), {
      status,
    });
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

describe("fetchChunk", () => {
  it("shares one request per chunk within a run", async () => {
    const fetchMock = serve((url) => `text of ${url.searchParams.get("runId")}`);
    const [x, y] = await Promise.all([fetchChunk(A, "chunk_00001"), fetchChunk(A, "chunk_00001")]);
    expect(x).toBe(y);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(x.pages).toEqual([3, 4]);
    expect(x.page).toBe(3); // the server sends only `pages`
  });

  it("fetches again for another run and never returns the old run's passage", async () => {
    serve((url) => `text of ${url.searchParams.get("runId")}`);
    expect((await fetchChunk(A, "chunk_00002")).text).toBe(`text of ${A.run_id}`);
    expect((await fetchChunk(B, "chunk_00002")).text).toBe(`text of ${B.run_id}`);
  });

  it("allows a retry after a failure", async () => {
    serve(() => "", 404);
    await expect(fetchChunk(A, "chunk_00003")).rejects.toThrow("gone");
    const fetchMock = serve(() => "back");
    expect((await fetchChunk(A, "chunk_00003")).text).toBe("back");
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });
});
