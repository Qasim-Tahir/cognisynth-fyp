// Browser storage scoped to one saved run. Keys carry the run_id
// (`cognisynth:v2:<runId>:<name>`), so data written for one paper is never read back for
// another. Storage can be missing or throw (private windows, blocked site data): every
// access is wrapped and falls back to "nothing stored".

import type { RunIdentity } from "./api";

const PREFIX = "cognisynth:v2";

export function runKey(runId: string, name: string): string {
  return `${PREFIX}:${runId}:${name}`;
}

type StorageKind = "local" | "session";

function storage(kind: StorageKind): Storage | null {
  try {
    if (typeof window === "undefined") return null;
    return kind === "local" ? window.localStorage : window.sessionStorage;
  } catch {
    return null;
  }
}

function readRaw(kind: StorageKind, key: string): string | null {
  try {
    return storage(kind)?.getItem(key) ?? null;
  } catch {
    return null;
  }
}

function writeRaw(kind: StorageKind, key: string, value: string | null): void {
  try {
    const store = storage(kind);
    if (!store) return;
    if (value === null) store.removeItem(key);
    else store.setItem(key, value);
  } catch {
    // Quota exceeded or storage blocked: the data simply isn't remembered.
  }
}

function parse<T>(raw: string | null): T | null {
  if (raw === null) return null;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return null;
  }
}

/** Reads a JSON value stored for this run, or null. Never returns another run's value. */
export function readRunValue<T>(runId: string, name: string): T | null {
  return parse<T>(readRaw("local", runKey(runId, name)));
}

export function writeRunValue(runId: string, name: string, value: unknown): void {
  writeRaw("local", runKey(runId, name), JSON.stringify(value));
}

export function removeRunValue(runId: string, name: string): void {
  writeRaw("local", runKey(runId, name), null);
}

// ── The selected run ─────────────────────────────────────────────────────────
// Each tab pins its own selection in sessionStorage; localStorage holds the default
// for new tabs and restarts.
const SELECTED_KEY = `${PREFIX}:selected`;

function isIdentity(value: unknown): value is RunIdentity {
  const v = value as Record<string, unknown> | null;
  return !!v && typeof v.run_id === "string" && typeof v.paper_sha256 === "string";
}

export function readSelectedRun(): RunIdentity | null {
  for (const kind of ["session", "local"] as const) {
    const value = parse<unknown>(readRaw(kind, SELECTED_KEY));
    if (isIdentity(value)) return { run_id: value.run_id, paper_sha256: value.paper_sha256 };
  }
  return null;
}

export function writeSelectedRun(identity: RunIdentity | null): void {
  const value = identity ? JSON.stringify({ run_id: identity.run_id, paper_sha256: identity.paper_sha256 }) : null;
  writeRaw("session", SELECTED_KEY, value);
  writeRaw("local", SELECTED_KEY, value);
}

// ── Per-run in-memory cache ──────────────────────────────────────────────────
/**
 * A Map that belongs to one run. `forRun(id)` returns the same map while the run is
 * unchanged and an empty one as soon as it changes, so cached chunks of the previous
 * paper can't resolve citations of the next one.
 */
export class RunScopedCache<V> {
  private runId: string | null = null;
  private map = new Map<string, V>();

  forRun(runId: string): Map<string, V> {
    if (runId !== this.runId) {
      this.runId = runId;
      this.map = new Map();
    }
    return this.map;
  }
}
