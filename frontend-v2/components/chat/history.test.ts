import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { runKey } from "@/lib/run-storage";

import { HISTORY_NAME, INTERRUPTED, MAX_MESSAGES, clearHistory, loadHistory, parseHistory, saveHistory } from "./history";
import type { ChatMessage } from "./messages";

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

const RUN_A = "aaaaaaaa-0000-0000-0000-000000000000";
const RUN_B = "bbbbbbbb-0000-0000-0000-000000000000";
const TS = "2026-10-15T10:00:00.000Z";
const msg = (id: string, extra: Partial<ChatMessage> = {}): ChatMessage => ({
  id,
  role: "user",
  content: `q ${id}`,
  timestamp: TS,
  ...extra,
});

let local: MemoryStorage;
beforeEach(() => {
  local = new MemoryStorage();
  vi.stubGlobal("window", { localStorage: local, sessionStorage: new MemoryStorage() });
});
afterEach(() => vi.unstubAllGlobals());

describe("run-scoped history", () => {
  it("preserves the retained answer's completeness on reload", () => {
    const completion = { complete: false, truncated: true, retried: false, producer: "row_repair", model: "m", finish_reason: "length",
      prior_completion: {complete:false,truncated:true,retried:true,producer:"generation",model:"m",finish_reason:"length"} };
    const history: ChatMessage[] = [msg("a", { role: "assistant", verified: true, completion })];
    saveHistory(RUN_A, history);
    expect(loadHistory(RUN_A)[0].completion).toEqual(completion);
  });
  it("round-trips a conversation under its run only", () => {
    const history = [msg("u1"), { id: "a1", role: "assistant", content: "a", timestamp: TS, verified: null, model: "m" } as ChatMessage];
    saveHistory(RUN_A, history);
    expect(loadHistory(RUN_A)).toEqual(history);
    expect(loadHistory(RUN_B)).toEqual([]);
    expect(local.getItem(runKey(RUN_A, HISTORY_NAME))).not.toBeNull();
  });

  it("removes the key when the conversation is empty or cleared", () => {
    saveHistory(RUN_A, [msg("u1")]);
    saveHistory(RUN_A, []);
    expect(local.getItem(runKey(RUN_A, HISTORY_NAME))).toBeNull();
    saveHistory(RUN_A, [msg("u1")]);
    clearHistory(RUN_A);
    expect(loadHistory(RUN_A)).toEqual([]);
  });

  it("keeps only the newest messages", () => {
    saveHistory(RUN_A, Array.from({ length: MAX_MESSAGES + 5 }, (_, i) => msg(`u${i}`)));
    const loaded = loadHistory(RUN_A);
    expect(loaded).toHaveLength(MAX_MESSAGES);
    expect(loaded[0].id).toBe("u5");
  });
});

describe("corrupted storage", () => {
  it("is an empty history", () => {
    local.setItem(runKey(RUN_A, HISTORY_NAME), "{not json");
    expect(loadHistory(RUN_A)).toEqual([]);
    local.setItem(runKey(RUN_A, HISTORY_NAME), JSON.stringify({ messages: [] }));
    expect(loadHistory(RUN_A)).toEqual([]);
    local.setItem(runKey(RUN_A, HISTORY_NAME), "null");
    expect(loadHistory(RUN_A)).toEqual([]);
  });

  it("drops bad entries and repeated ids but keeps the good ones", () => {
    const parsed = parseHistory([
      msg("u1"),
      null,
      "text",
      { id: "x", role: "system", content: "no", timestamp: TS },
      { id: "y", role: "user", content: 4, timestamp: TS },
      { id: "z", role: "user", content: "no timestamp" },
      msg("u1", { content: "duplicate" }),
      msg("u2"),
    ]);
    expect(parsed.map((m) => m.id)).toEqual(["u1", "u2"]);
    expect(parsed[0].content).toBe("q u1");
  });

  it("sanitises an answer's verdict fields", () => {
    const [m] = parseHistory([
      {
        id: "a1",
        role: "assistant",
        content: "a",
        timestamp: TS,
        verified: "yes",
        flags: [{ claim: 4 }, { claim: "ok" }],
        checks: { claims: "x" },
        model: "",
      },
    ]);
    expect(m).toEqual({ id: "a1", role: "assistant", content: "a", timestamp: TS, flags: [{ claim: "ok" }] });
  });
});

describe("questions that were in flight", () => {
  it("come back as failed with a Retry-able message, not as endlessly pending", () => {
    const [m] = parseHistory([msg("u1", { status: "pending" })]);
    expect(m).toMatchObject({ status: "failed", error: INTERRUPTED });
  });

  it("stay pending when this page still has the request in flight, or when viewing another tab's writes", () => {
    const stored = [msg("u1", { status: "pending" }), msg("u2", { status: "pending" })];
    expect(parseHistory(stored, new Set(["u1"])).map((m) => m.status)).toEqual(["pending", "failed"]);
    expect(parseHistory(stored, "all").map((m) => m.status)).toEqual(["pending", "pending"]);
  });

  it("keep their stored error", () => {
    const error = { kind: "unreachable", message: "down", status: 0 };
    const [m] = parseHistory([msg("u1", { status: "failed", error } as Partial<ChatMessage>)]);
    expect(m.error).toEqual(error);
    expect(parseHistory([msg("u2", { status: "failed" })])[0].error).toEqual(INTERRUPTED);
  });
});
