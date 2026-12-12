"use client";

// Reads the three status routes (all GET) on mount and on `refresh`. Each answer keeps its
// own error, so one failing route doesn't hide the others. A response that finishes after
// a newer refresh started (or after unmount) is dropped.

import { useCallback, useEffect, useRef, useState } from "react";

import { fetchJson, type RunIdentity } from "@/lib/api";

import type { PipelineProgress } from "./format";

export interface Health {
  status: string;
  pipeline: string;
  uptime_s: number;
}

export interface PipelineStatus {
  running: boolean;
  progress: PipelineProgress | null;
}

export interface ChatStatus {
  paper: RunIdentity | null;
  busy: boolean;
}

export interface Answer<T> {
  data: T | null;
  error: unknown;
}

export interface ServerStatus {
  loading: boolean;
  health: Answer<Health>;
  pipeline: Answer<PipelineStatus>;
  chat: Answer<ChatStatus>;
  checkedAt: Date | null;
}

const NO_ANSWER = { data: null, error: null };

/** Each route gets this long; a stalled one becomes that card's error. */
export const REQUEST_TIMEOUT_MS = 8000;

/** A 200 whose body isn't a JSON object (say, an HTML page from something else on the port) is an error. */
export function expectObject<T>(body: unknown): T {
  if (!body || typeof body !== "object" || Array.isArray(body)) {
    throw new Error("The server sent a response this page can't read.");
  }
  return body as T;
}

async function readStatus<T>(path: string): Promise<T> {
  // A timeout reaches apiFetch as a TimeoutError, which it reports as the unreachable-server message.
  return expectObject<T>(await fetchJson<unknown>(path, { signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS) }));
}

function answer<T>(result: PromiseSettledResult<T>): Answer<T> {
  return result.status === "fulfilled" ? { data: result.value, error: null } : { data: null, error: result.reason };
}

export function useServerStatus(): ServerStatus & { refresh: () => Promise<void> } {
  const [state, setState] = useState<ServerStatus>({
    loading: true,
    health: NO_ANSWER,
    pipeline: NO_ANSWER,
    chat: NO_ANSWER,
    checkedAt: null,
  });
  const generation = useRef(0);

  const refresh = useCallback(async () => {
    const token = ++generation.current;
    setState((prev) => ({ ...prev, loading: true }));
    const [health, pipeline, chat] = await Promise.allSettled([
      readStatus<Health>("/api/health"),
      readStatus<PipelineStatus>("/api/pipeline-status"),
      readStatus<ChatStatus>("/api/chat-status"),
    ]);
    if (token !== generation.current) return;
    setState({ loading: false, health: answer(health), pipeline: answer(pipeline), chat: answer(chat), checkedAt: new Date() });
  }, []);

  // Unmounting makes any answer still on its way stale.
  const discardPending = useCallback(() => {
    generation.current++;
  }, []);

  useEffect(() => {
    const first = window.setTimeout(() => void refresh(), 0);
    return () => {
      window.clearTimeout(first);
      discardPending();
    };
  }, [refresh, discardPending]);

  return { ...state, refresh };
}
