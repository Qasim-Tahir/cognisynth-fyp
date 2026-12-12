import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { UNREACHABLE_MESSAGE } from "@/lib/api";
import { runKey } from "@/lib/run-storage";

import { ChatController, parseChatStatus, type ChatContextInput, DEFAULT_DEPS } from "./chat-controller";
import { HISTORY_NAME } from "./history";

const A = { run_id: "aaaaaaaa-0000-0000-0000-000000000000", paper_sha256: "a".repeat(64) };
const B = { run_id: "bbbbbbbb-0000-0000-0000-000000000000", paper_sha256: "b".repeat(64) };

class MemoryStorage implements Storage {
  private data = new Map<string, string>();
  get length() {
    return this.data.size;
  }
  clear() {
    this.data.clear();
  }
  getItem(key: string) {
    return this.data.get(key) ?? null;
  }
  key(index: number) {
    return [...this.data.keys()][index] ?? null;
  }
  removeItem(key: string) {
    this.data.delete(key);
  }
  setItem(key: string, value: string) {
    this.data.set(key, value);
  }
}

type Handler = (body: Record<string, unknown> | null) => Response | Promise<Response>;

const json = (status: number, body: unknown) => new Response(JSON.stringify(body), { status });

/** A server that is only a table of handlers; every request is recorded. No network is touched. */
function stubServer(routes: Record<string, Handler>) {
  const calls: { method: string; path: string; body: Record<string, unknown> | null }[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      const method = init?.method ?? "GET";
      const path = new URL(url).pathname;
      const body = typeof init?.body === "string" ? (JSON.parse(init.body) as Record<string, unknown>) : null;
      calls.push({ method, path, body });
      const handler = routes[`${method} ${path}`];
      if (!handler) return json(404, { error: `no route ${method} ${path}` });
      return handler(body);
    }),
  );
  return {
    calls,
    count: (method: string, path: string) => calls.filter((c) => c.method === method && c.path === path).length,
  };
}

const ANSWER = {
  answer: "DeepSeek-OCR compresses pages to 100 vision tokens [Ref: chunk_00012].",
  verified: true,
  flags: [],
  unchecked: [],
  checks: { claims: 1, supported: 1, flagged: 0, unchecked: 0 },
  model: "gemini-test",
  paper: A,
};

const active = (paper: unknown) => (): Response => json(200, { paper, busy: false });

function context(identity: ChatContextInput["identity"], extra: Partial<ChatContextInput> = {}): ChatContextInput {
  return { identity, retrieval: true, pipelineRunning: false, ...extra };
}

let local: MemoryStorage;
let n = 0;

function make() {
  return new ChatController({ ...DEFAULT_DEPS, newId: () => `id-${++n}`, now: () => new Date("2026-10-15T10:00:00Z") });
}

const settle = (chat: ChatController, kind: string) => vi.waitFor(() => expect(chat.availability().kind).toBe(kind));

beforeEach(() => {
  n = 0;
  local = new MemoryStorage();
  vi.stubGlobal("window", { localStorage: local, sessionStorage: new MemoryStorage() });
});

afterEach(() => vi.unstubAllGlobals());

describe("parseChatStatus", () => {
  it("accepts the server's shape", () => {
    expect(parseChatStatus({ paper: A, busy: false })).toEqual({ paper: A, busy: false });
    expect(parseChatStatus({ paper: null, busy: true })).toEqual({ paper: null, busy: true });
  });

  it("rejects anything else", () => {
    expect(() => parseChatStatus("<html>")).toThrow(/can't read/);
    expect(() => parseChatStatus({ paper: { run_id: 1 }, busy: false })).toThrow();
    expect(() => parseChatStatus({ paper: null })).toThrow();
  });
});

describe("ask -> answer", () => {
  it("sends prior answered pairs for follow-ups and clears context across paper switches", async () => {
    let current = A;
    const server = stubServer({
      "GET /api/chat-status": () => json(200, {paper:current,busy:false}),
      "POST /api/chat": () => json(200, ANSWER),
    });
    const chat = make();
    chat.setContext(context(A)); await settle(chat,"active");
    chat.send("Tell me about FooNet.");
    await vi.waitFor(()=>expect(chat.getState().messages).toHaveLength(2));
    chat.send("What about its training cost?");
    await vi.waitFor(()=>expect(chat.getState().messages).toHaveLength(4));
    const posts=server.calls.filter(c=>c.path==="/api/chat");
    expect(posts[1].body?.conversation).toEqual({run_id:A.run_id,turns:[
      {role:"user",content:"Tell me about FooNet."},{role:"assistant",content:ANSWER.answer},
    ]});
    current=B;
    chat.setContext(context(B)); await settle(chat,"active");
    chat.send("What about its training cost?");
    await vi.waitFor(()=>expect(chat.getState().messages).toHaveLength(2));
    expect(server.calls.filter(c=>c.path==="/api/chat").at(-1)?.body?.conversation).toBeUndefined();
  });
  it("posts the question with the run identity and stores the verified answer", async () => {
    const server = stubServer({
      "GET /api/chat-status": active(A),
      "POST /api/chat": () => json(200, ANSWER),
    });
    const chat = make();
    chat.setContext(context(A));
    await settle(chat, "active");

    expect(chat.send("  What is the token budget of DeepSeek-OCR?  ")).toBe(true);
    expect(chat.getState().messages[0]).toMatchObject({ role: "user", status: "pending" });
    expect(chat.composerBlock()).toMatch(/waiting/i); // one question at a time
    expect(chat.send("another")).toBe(false);

    await vi.waitFor(() => expect(chat.getState().messages).toHaveLength(2));
    const [question, answer] = chat.getState().messages;
    expect(question).toMatchObject({ role: "user", content: "What is the token budget of DeepSeek-OCR?" });
    expect(question.status).toBeUndefined();
    expect(answer).toMatchObject({ role: "assistant", verified: true, model: "gemini-test" });

    const post = server.calls.find((c) => c.method === "POST" && c.path === "/api/chat");
    expect(post?.body).toEqual({
      message: "What is the token budget of DeepSeek-OCR?",
      runId: A.run_id,
      paperSha256: A.paper_sha256,
    });
    expect(JSON.parse(local.getItem(runKey(A.run_id, HISTORY_NAME)) ?? "[]")).toHaveLength(2);
    expect(server.count("POST", "/api/runs/activate")).toBe(0);
  });

  it("refuses an empty question", async () => {
    stubServer({ "GET /api/chat-status": active(A) });
    const chat = make();
    chat.setContext(context(A));
    await settle(chat, "active");
    expect(chat.send("   ")).toBe(false);
    expect(chat.getState().messages).toEqual([]);
  });

  it("treats an answer without text as a server error the user can retry", async () => {
    stubServer({ "GET /api/chat-status": active(A), "POST /api/chat": () => json(200, { answer: "  " }) });
    const chat = make();
    chat.setContext(context(A));
    await settle(chat, "active");
    chat.send("hello?");
    await vi.waitFor(() => expect(chat.getState().messages[0].status).toBe("failed"));
    expect(chat.getState().messages[0].error?.message).toMatch(/without any text/);
    expect(chat.getState().messages).toHaveLength(1);
  });
});

describe("ask -> 409 not active -> activate -> retry", () => {
  it("never activates by itself, then answers after an explicit activation and a retry", async () => {
    let activated = false;
    const server = stubServer({
      // The tab believed this paper was active; by the time it asks, the server has moved on.
      "GET /api/chat-status": () => json(200, { paper: activated ? A : null, busy: false }),
      "POST /api/chat": () =>
        activated ? json(200, ANSWER) : json(409, { error: "Activate this saved paper for chat first." }),
      "POST /api/runs/activate": () => {
        activated = true;
        return json(200, { paper: A, chat_ready: true });
      },
    });
    const chat = make();
    // First status read says "active" for A so the question goes out and is refused.
    let reads = 0;
    const route = vi.mocked(fetch);
    const real = route.getMockImplementation()!;
    route.mockImplementation(async (url, init) => {
      if (String(url).includes("/api/chat-status") && reads++ === 0) return json(200, { paper: A, busy: false });
      return real(url, init);
    });

    chat.setContext(context(A));
    await settle(chat, "active");

    chat.send("What is the token budget?");
    await vi.waitFor(() => expect(chat.getState().messages[0].status).toBe("failed"));
    const failed = chat.getState().messages[0];
    expect(failed.error).toMatchObject({ kind: "not-active", status: 409, message: "Activate this saved paper for chat first." });
    // The refusal made the controller re-read the status: now inactive. Nothing was activated.
    await settle(chat, "inactive");
    expect(server.count("POST", "/api/runs/activate")).toBe(0);
    expect(chat.retry(failed.id)).toBe(false); // blocked until chat is active
    expect(chat.composerBlock()).toMatch(/activate chat/i);

    await chat.activate();
    expect(server.count("POST", "/api/runs/activate")).toBe(1);
    expect(server.calls.find((c) => c.path === "/api/runs/activate")?.body).toEqual({
      runId: A.run_id,
      paperSha256: A.paper_sha256,
    });
    expect(chat.availability().kind).toBe("active");

    expect(chat.retry(failed.id)).toBe(true);
    await vi.waitFor(() => expect(chat.getState().messages).toHaveLength(2));
    const [question, answer] = chat.getState().messages;
    expect(question).toMatchObject({ id: failed.id, content: "What is the token budget?" });
    expect(question.status).toBeUndefined();
    expect(question.error).toBeUndefined();
    expect(answer.role).toBe("assistant");
    expect(server.count("POST", "/api/chat")).toBe(2);
  });

  it("does not activate on load, even when the paper is not active", async () => {
    const server = stubServer({ "GET /api/chat-status": active(B) });
    const chat = make();
    chat.setContext(context(A));
    await settle(chat, "inactive");
    expect(chat.availability()).toMatchObject({ kind: "inactive", canActivate: true, other: B });
    expect(server.count("POST", "/api/runs/activate")).toBe(0);
    expect(chat.send("hi")).toBe(false);
    expect(server.count("POST", "/api/chat")).toBe(0);
  });

  it("will not activate a paper whose saved vectors are missing", async () => {
    const server = stubServer({ "GET /api/chat-status": active(null) });
    const chat = make();
    chat.setContext(context(A, { retrieval: false }));
    await settle(chat, "inactive");
    expect(chat.availability()).toMatchObject({ canActivate: false, blockReason: expect.stringMatching(/vectors missing/i) });
    await chat.activate();
    expect(server.count("POST", "/api/runs/activate")).toBe(0);
  });

  it("keeps the server's text when activation fails, and can be retried", async () => {
    let attempts = 0;
    stubServer({
      "GET /api/chat-status": active(null),
      "POST /api/runs/activate": () =>
        ++attempts === 1 ? json(409, { error: "Graph is busy. Wait for processing, activation or chat to finish." }) : json(200, {}),
    });
    const chat = make();
    chat.setContext(context(A));
    await settle(chat, "inactive");
    await chat.activate();
    expect(chat.getState().activation).toMatchObject({
      phase: "failed",
      error: { message: "Graph is busy. Wait for processing, activation or chat to finish." },
    });
    await chat.activate();
    expect(attempts).toBe(2);
  });

  it("blocks chat while a pipeline runs", async () => {
    stubServer({ "GET /api/chat-status": active(A) });
    const chat = make();
    chat.setContext(context(A, { pipelineRunning: true }));
    expect(chat.availability().kind).toBe("blocked");
    expect(chat.send("hi")).toBe(false);
  });
});

describe("ask -> unreachable -> retry", () => {
  it("words the unreachable server on its own and retries the same message", async () => {
    let up = false;
    const server = stubServer({
      "GET /api/chat-status": active(A),
      "POST /api/chat": () => json(200, ANSWER),
    });
    const chat = make();
    chat.setContext(context(A));
    await settle(chat, "active");

    const real = vi.mocked(fetch).getMockImplementation()!;
    vi.mocked(fetch).mockImplementation(async (url, init) => {
      if (!up && init?.method === "POST") throw new TypeError("Failed to fetch");
      return real(url, init);
    });

    chat.send("Which datasets are used?");
    await vi.waitFor(() => expect(chat.getState().messages[0].status).toBe("failed"));
    const failed = chat.getState().messages[0];
    expect(failed.error).toEqual({ kind: "unreachable", status: 0, message: UNREACHABLE_MESSAGE });
    expect(chat.getState().messages).toHaveLength(1);

    up = true;
    expect(chat.retry(failed.id)).toBe(true);
    expect(chat.getState().messages[0].status).toBe("pending");
    await vi.waitFor(() => expect(chat.getState().messages).toHaveLength(2));
    expect(chat.getState().messages.filter((m) => m.role === "user")).toHaveLength(1); // not duplicated
    expect(server.count("POST", "/api/chat")).toBe(1); // the failed attempt never reached the server stub
  });

  it("keeps a rate-limit message as the server wrote it", async () => {
    stubServer({
      "GET /api/chat-status": active(A),
      "POST /api/chat": () => json(429, { error: "Gemini quota exhausted; try again after 12:00 PKT." }),
    });
    const chat = make();
    chat.setContext(context(A));
    await settle(chat, "active");
    chat.send("hello");
    await vi.waitFor(() => expect(chat.getState().messages[0].status).toBe("failed"));
    expect(chat.getState().messages[0].error).toEqual({
      kind: "rate-limit",
      status: 429,
      message: "Gemini quota exhausted; try again after 12:00 PKT.",
    });
  });
});

describe("switching the paper", () => {
  it("shows each run's own conversation", async () => {
    stubServer({ "GET /api/chat-status": active(A), "POST /api/chat": () => json(200, ANSWER) });
    const chat = make();
    chat.setContext(context(A));
    await settle(chat, "active");
    chat.send("question about A");
    await vi.waitFor(() => expect(chat.getState().messages).toHaveLength(2));

    chat.setContext(context(B));
    expect(chat.getState().runId).toBe(B.run_id);
    expect(chat.getState().messages).toEqual([]); // B has none
    expect(chat.availability().kind).toBe("checking");

    chat.setContext(context(A));
    expect(chat.getState().messages.map((m) => m.role)).toEqual(["user", "assistant"]);
    expect(chat.getState().messages[0].content).toBe("question about A");
  });

  it("writes an answer that arrives after the switch into the run it was asked in", async () => {
    let release!: () => void;
    const gate = new Promise<void>((resolve) => (release = resolve));
    stubServer({
      "GET /api/chat-status": active(A),
      "POST /api/chat": async () => {
        await gate;
        return json(200, ANSWER);
      },
    });
    const chat = make();
    chat.setContext(context(A));
    await settle(chat, "active");
    chat.send("slow question about A");

    chat.setContext(context(B));
    release();
    await vi.waitFor(() => expect(JSON.parse(local.getItem(runKey(A.run_id, HISTORY_NAME)) ?? "[]")).toHaveLength(2));
    expect(chat.getState().messages).toEqual([]); // B's view is untouched
    expect(local.getItem(runKey(B.run_id, HISTORY_NAME))).toBeNull();

    chat.setContext(context(A));
    expect(chat.getState().messages).toHaveLength(2);
    expect(chat.getState().messages[0].status).toBeUndefined();
  });

  it("drops a status read that finishes after the switch", async () => {
    let resolveA!: (r: Response) => void;
    let first = true;
    stubServer({
      "GET /api/chat-status": () => {
        if (first) {
          first = false;
          return new Promise<Response>((resolve) => (resolveA = resolve));
        }
        return json(200, { paper: null, busy: false });
      },
    });
    const chat = make();
    chat.setContext(context(A));
    chat.setContext(context(B));
    await settle(chat, "inactive");
    resolveA(json(200, { paper: A, busy: false })); // A's late answer says "A is active"
    await new Promise((r) => setTimeout(r, 10));
    expect(chat.availability().kind).toBe("inactive"); // still B's truth
  });
});

describe("clear and corrupted history", () => {
  it("clears the conversation and its stored copy", async () => {
    stubServer({ "GET /api/chat-status": active(A), "POST /api/chat": () => json(200, ANSWER) });
    const chat = make();
    chat.setContext(context(A));
    await settle(chat, "active");
    chat.send("hello");
    await vi.waitFor(() => expect(chat.getState().messages).toHaveLength(2));
    chat.clear();
    expect(chat.getState().messages).toEqual([]);
    expect(local.getItem(runKey(A.run_id, HISTORY_NAME))).toBeNull();
  });

  it("an answer for a conversation cleared in flight is dropped", async () => {
    let release!: () => void;
    const gate = new Promise<void>((resolve) => (release = resolve));
    const server = stubServer({
      "GET /api/chat-status": active(A),
      "POST /api/chat": async () => {
        await gate;
        return json(200, ANSWER);
      },
    });
    const chat = make();
    chat.setContext(context(A));
    await settle(chat, "active");
    chat.send("hello");
    chat.clear();
    release();
    await vi.waitFor(() => expect(server.count("POST", "/api/chat")).toBe(1));
    await new Promise((r) => setTimeout(r, 10));
    expect(chat.getState().messages).toEqual([]);
  });

  it("starts empty when the stored history is corrupted", () => {
    local.setItem(runKey(A.run_id, HISTORY_NAME), "{not json");
    stubServer({ "GET /api/chat-status": active(A) });
    const chat = make();
    chat.setContext(context(A));
    expect(chat.getState().messages).toEqual([]);
  });
});

describe("status read errors", () => {
  it("reports an unreachable server instead of guessing", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(new TypeError("Failed to fetch"))));
    const chat = make();
    chat.setContext(context(A));
    await settle(chat, "unknown");
    expect(chat.composerBlock()).toMatch(/could not be read/);
  });
});

describe("a question in flight when the page or the paper changes", () => {
  /** A server whose /api/chat waits until `release()`. */
  function slowServer() {
    let release!: () => void;
    const gate = new Promise<void>((resolve) => (release = resolve));
    const server = stubServer({
      "GET /api/chat-status": active(A),
      "POST /api/chat": async () => {
        await gate;
        return json(200, ANSWER);
      },
    });
    return { server, release: () => release() };
  }

  it("stays pending across A -> B -> A, blocks the composer, and the late answer lands once", async () => {
    const { server, release } = slowServer();
    const chat = make();
    chat.setContext(context(A));
    await settle(chat, "active");
    chat.send("slow question about A");

    chat.setContext(context(B)); // the page was left / another paper shown
    chat.setContext(context(A)); // and came back while the request is still running
    const [question] = chat.getState().messages;
    expect(question).toMatchObject({ role: "user", status: "pending" });
    expect(question.error).toBeUndefined(); // not "interrupted"
    await settle(chat, "active");
    expect(chat.composerBlock()).toMatch(/waiting/i);
    expect(chat.send("a second one")).toBe(false);

    release();
    await vi.waitFor(() => expect(chat.getState().messages).toHaveLength(2));
    expect(chat.getState().messages.map((m) => m.role)).toEqual(["user", "assistant"]);
    expect(chat.getState().messages[0].status).toBeUndefined();
    expect(server.count("POST", "/api/chat")).toBe(1);
    expect(JSON.parse(local.getItem(runKey(A.run_id, HISTORY_NAME)) ?? "[]")).toHaveLength(2);
  });

  it("a fresh page (new controller) shows the same stored question as interrupted, not pending", async () => {
    const { release } = slowServer();
    const first = make();
    first.setContext(context(A));
    await settle(first, "active");
    first.send("question");
    const reloaded = make(); // a page reload: nothing in flight there
    reloaded.setContext(context(A));
    expect(reloaded.getState().messages[0]).toMatchObject({
      status: "failed",
      error: { message: expect.stringMatching(/closed or reloaded/) },
    });
    release();
    await vi.waitFor(() => expect(first.getState().messages).toHaveLength(2));
  });

  it("keeps messages another writer added while the answer was pending", async () => {
    const { release } = slowServer();
    const chat = make();
    chat.setContext(context(A));
    await settle(chat, "active");
    chat.send("question from this tab");
    const mine = JSON.parse(local.getItem(runKey(A.run_id, HISTORY_NAME)) ?? "[]");

    // Another tab appends a finished exchange to the same run's history.
    const ts = "2026-10-15T09:00:00.000Z";
    local.setItem(
      runKey(A.run_id, HISTORY_NAME),
      JSON.stringify([
        ...mine,
        { id: "other-q", role: "user", content: "asked in another tab", timestamp: ts },
        { id: "other-a", role: "assistant", content: "answered in another tab", timestamp: ts },
      ]),
    );
    release();
    await vi.waitFor(() => expect(chat.getState().messages).toHaveLength(4));
    const ids = chat.getState().messages.map((m) => m.id);
    expect(ids[0]).toBe(mine[0].id);
    expect(chat.getState().messages[1].role).toBe("assistant"); // the answer sits right after its question
    expect(ids.slice(2)).toEqual(["other-q", "other-a"]);
    expect(JSON.parse(local.getItem(runKey(A.run_id, HISTORY_NAME)) ?? "[]").map((m: { id: string }) => m.id)).toEqual(ids);
  });

  it("shows another tab's write for the current run on a storage event, and ignores other keys", async () => {
    stubServer({ "GET /api/chat-status": active(A) });
    const chat = make();
    chat.setContext(context(A));
    await settle(chat, "active");
    const ts = "2026-10-15T09:00:00.000Z";
    local.setItem(
      runKey(A.run_id, HISTORY_NAME),
      JSON.stringify([
        { id: "q", role: "user", content: "from the other tab", timestamp: ts },
        { id: "p", role: "user", content: "still waiting there", timestamp: ts, status: "pending" },
      ]),
    );
    chat.handleStorage(runKey(B.run_id, HISTORY_NAME)); // someone else's paper: nothing to do
    expect(chat.getState().messages).toEqual([]);
    chat.handleStorage(runKey(A.run_id, HISTORY_NAME));
    expect(chat.getState().messages.map((m) => [m.id, m.status])).toEqual([
      ["q", undefined],
      ["p", "pending"], // in flight in the other tab, not lost
    ]);
    expect(chat.composerBlock()).toMatch(/waiting/i);

    local.removeItem(runKey(A.run_id, HISTORY_NAME)); // the other tab cleared the chat
    chat.handleStorage(runKey(A.run_id, HISTORY_NAME));
    expect(chat.getState().messages).toEqual([]);
  });

  it("still works when browser storage is blocked (the conversation lives in memory)", async () => {
    vi.stubGlobal("window", {
      get localStorage(): Storage {
        throw new DOMException("blocked", "SecurityError");
      },
      sessionStorage: new MemoryStorage(),
    });
    stubServer({ "GET /api/chat-status": active(A), "POST /api/chat": () => json(200, ANSWER) });
    const chat = make();
    chat.setContext(context(A));
    await settle(chat, "active");
    chat.send("hello");
    await vi.waitFor(() => expect(chat.getState().messages).toHaveLength(2));
    expect(chat.getState().messages.map((m) => m.role)).toEqual(["user", "assistant"]);
  });
});

describe("activation finishing after the paper changed", () => {
  it("still re-reads the chat status for the paper now shown", async () => {
    let release!: () => void;
    const gate = new Promise<void>((resolve) => (release = resolve));
    let activated = false;
    const server = stubServer({
      "GET /api/chat-status": () => json(200, { paper: activated ? A : null, busy: false }),
      "POST /api/runs/activate": async () => {
        await gate;
        activated = true;
        return json(200, {});
      },
    });
    const chat = make();
    chat.setContext(context(A));
    await settle(chat, "inactive");
    const activation = chat.activate();
    expect(chat.getState().activation.phase).toBe("activating");

    chat.setContext(context(B));
    await settle(chat, "inactive");
    const reads = server.count("GET", "/api/chat-status");
    release();
    await activation;
    expect(server.count("GET", "/api/chat-status")).toBeGreaterThan(reads); // re-read although B is shown
    expect(chat.getState().activation.phase).toBe("idle"); // B's panel isn't touched by A's result
    expect(chat.availability()).toMatchObject({ kind: "inactive", other: A });
  });

  it("shows A's activation as running when the tab returns to A before it finishes", async () => {
    let release!: () => void;
    const gate = new Promise<void>((resolve) => (release = resolve));
    const server = stubServer({
      "GET /api/chat-status": active(null),
      "POST /api/runs/activate": async () => {
        await gate;
        return json(200, {});
      },
    });
    const chat = make();
    chat.setContext(context(A));
    await settle(chat, "inactive");
    const activation = chat.activate();
    chat.setContext(context(B));
    expect(chat.getState().activation.phase).toBe("idle");
    chat.setContext(context(A));
    expect(chat.getState().activation.phase).toBe("activating");
    await chat.activate(); // no second request while one runs
    expect(server.count("POST", "/api/runs/activate")).toBe(1);
    release();
    await activation;
  });
});

describe("status re-checks", () => {
  it("keeps the last answer on screen while re-reading (no 'Checking…' on every focus)", async () => {
    let first = true;
    stubServer({
      "GET /api/chat-status": async () => {
        if (first) {
          first = false;
          return json(200, { paper: A, busy: false });
        }
        await new Promise((r) => setTimeout(r, 30));
        return json(200, { paper: A, busy: false });
      },
    });
    const chat = make();
    chat.setContext(context(A));
    await settle(chat, "active");
    const pending = chat.refreshStatus();
    expect(chat.availability().kind).toBe("active");
    await pending;
    expect(chat.availability().kind).toBe("active");
  });

  it("an error stays an error across re-checks instead of flipping back to checking", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(new TypeError("Failed to fetch"))));
    const chat = make();
    chat.setContext(context(A));
    await settle(chat, "unknown");
    const kinds: string[] = [];
    chat.subscribe(() => kinds.push(chat.availability().kind));
    await chat.refreshStatus();
    expect(kinds).not.toContain("checking");
  });
});
