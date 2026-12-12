import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  RunScopedCache,
  readRunValue,
  readSelectedRun,
  removeRunValue,
  runKey,
  writeRunValue,
  writeSelectedRun,
} from "./run-storage";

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

const A = { run_id: "aaaaaaaa-0000-0000-0000-000000000000", paper_sha256: "a".repeat(64) };
const B = { run_id: "bbbbbbbb-0000-0000-0000-000000000000", paper_sha256: "b".repeat(64) };

let local: MemoryStorage;
let session: MemoryStorage;

beforeEach(() => {
  local = new MemoryStorage();
  session = new MemoryStorage();
  vi.stubGlobal("window", { localStorage: local, sessionStorage: session });
});

afterEach(() => vi.unstubAllGlobals());

describe("run-scoped values", () => {
  it("keys include the run id", () => {
    expect(runKey(A.run_id, "chat")).toBe(`cognisynth:v2:${A.run_id}:chat`);
  });

  it("never returns another run's value", () => {
    writeRunValue(A.run_id, "chat", [{ role: "user", content: "about A" }]);
    expect(readRunValue(A.run_id, "chat")).toEqual([{ role: "user", content: "about A" }]);
    expect(readRunValue(B.run_id, "chat")).toBeNull();
    removeRunValue(A.run_id, "chat");
    expect(readRunValue(A.run_id, "chat")).toBeNull();
  });

  it("treats corrupt JSON as nothing stored", () => {
    local.setItem(runKey(A.run_id, "chat"), "{not json");
    expect(readRunValue(A.run_id, "chat")).toBeNull();
  });

  it("survives storage that throws", () => {
    vi.stubGlobal("window", {
      get localStorage(): Storage {
        throw new DOMException("blocked", "SecurityError");
      },
      get sessionStorage(): Storage {
        throw new DOMException("blocked", "SecurityError");
      },
    });
    expect(() => writeRunValue(A.run_id, "chat", [])).not.toThrow();
    expect(readRunValue(A.run_id, "chat")).toBeNull();
    expect(readSelectedRun()).toBeNull();
  });

  it("is a no-op without a window (server render)", () => {
    vi.unstubAllGlobals();
    expect(readRunValue(A.run_id, "chat")).toBeNull();
  });
});

describe("selected run", () => {
  it("prefers this tab's selection over the browser default", () => {
    writeSelectedRun(A);
    session.setItem("cognisynth:v2:selected", JSON.stringify(B));
    expect(readSelectedRun()).toEqual(B);
  });

  it("falls back to the browser default in a new tab", () => {
    writeSelectedRun(A);
    session.clear();
    expect(readSelectedRun()).toEqual(A);
  });

  it("ignores malformed selections and keeps only the identity", () => {
    session.setItem("cognisynth:v2:selected", JSON.stringify({ run_id: 5 }));
    local.setItem("cognisynth:v2:selected", JSON.stringify({ ...A, title: "extra" }));
    expect(readSelectedRun()).toEqual(A);
  });

  it("clears both stores", () => {
    writeSelectedRun(A);
    writeSelectedRun(null);
    expect(readSelectedRun()).toBeNull();
  });
});

describe("RunScopedCache", () => {
  it("keeps entries for the same run and drops them when the run changes", () => {
    const cache = new RunScopedCache<number>();
    cache.forRun(A.run_id).set("chunk_00001", 1);
    expect(cache.forRun(A.run_id).get("chunk_00001")).toBe(1);
    expect(cache.forRun(B.run_id).get("chunk_00001")).toBeUndefined();
    expect(cache.forRun(A.run_id).get("chunk_00001")).toBeUndefined();
  });
});
