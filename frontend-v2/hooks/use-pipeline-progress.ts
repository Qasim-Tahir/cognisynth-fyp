"use client";

import { useEffect, useState } from "react";

import { API_BASE_URL } from "@/lib/api";

// Mirrors the run state server.js publishes on GET /api/progress (see `progress` there).
export type StageStatus = "pending" | "running" | "done" | "failed";

export interface PipelineStage {
  id: string;
  label: string;
  status: StageStatus;
  startedAt: number | null;
  finishedAt: number | null;
}

export interface PipelineRun {
  id: number;
  file: string;
  status: "running" | "done" | "failed";
  startedAt: number;
  finishedAt: number | null;
  stages: PipelineStage[];
  step: { label: string; done: number | null; total: number | null } | null;
  waits: {
    count: number;
    seconds: number;
    last: { seconds: number; reason: string; model: string; at: number } | null;
  };
  warnings: string[];
  error: { stage: string | null; message: string; detail: string } | null;
  serverNow: number;
  /** Added on receipt: server clock minus browser clock, in ms. */
  clockOffset?: number;
}


/**
 * Live pipeline state while `active` is true. Every server message is the whole run
 * state, so a reconnect (EventSource retries on its own) needs no merging. The stream
 * first replays the previous run; it is ignored until a run is seen while running, and
 * that run is then followed to its end (done or failed).
 */
export function usePipelineProgress(active: boolean): PipelineRun | null {
  return usePipelineStream(active).run;
}

export interface PipelineStream {
  run: PipelineRun | null;
  /** The stream failed repeatedly and has produced nothing since: show "Live progress unavailable". */
  unavailable: boolean;
}

const NO_STREAM: PipelineStream = { run: null, unavailable: false };

/** Reconnects after the browser gave up on the stream (it never retries a CLOSED one). */
const MAX_STREAM_ERRORS = 3;

export function streamRetryDelayMs(errors: number): number {
  return Math.min(4000, 500 * 2 ** Math.max(0, errors - 1));
}

/**
 * Like usePipelineProgress, plus `unavailable`. The state belongs to one stream session:
 * it is cleared whenever `active` changes, so a run from an earlier session never shows.
 * When the browser closes the stream (a refused or failed response), it is reopened with a
 * short backoff up to MAX_STREAM_ERRORS times; after that many errors in a row with no
 * message in between, `unavailable` is set (the next message clears it).
 */
export function usePipelineStream(active: boolean): PipelineStream {
  const [state, setState] = useState<PipelineStream>(NO_STREAM);
  const [sessionActive, setSessionActive] = useState(active);
  if (sessionActive !== active) {
    setSessionActive(active);
    setState(NO_STREAM);
  }

  useEffect(() => {
    if (!active) return;
    let followed: number | null = null;
    let errors = 0;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let source: EventSource | null = null;

    const open = () => {
      source = new EventSource(`${API_BASE_URL}/api/progress`);
      source.onmessage = (e) => {
        errors = 0;
        try {
          const next = JSON.parse(e.data) as PipelineRun | null;
          if (!next) return;
          if (next.status === "running" && followed !== next.id) followed = next.id;
          if (next.id === followed) setState({ run: { ...next, clockOffset: next.serverNow - Date.now() }, unavailable: false });
        } catch {
          /* ignore a malformed message; the next one carries the full state */
        }
      };
      source.onerror = () => {
        errors += 1;
        if (errors >= MAX_STREAM_ERRORS) setState((prev) => (prev.unavailable ? prev : { ...prev, unavailable: true }));
        if (source?.readyState === EventSource.CLOSED && errors < MAX_STREAM_ERRORS) {
          timer = setTimeout(open, streamRetryDelayMs(errors));
        }
      };
    };
    open();

    return () => {
      clearTimeout(timer);
      source?.close();
    };
  }, [active]);

  return active ? state : NO_STREAM;
}

/** Seconds since `since` (server clock), re-rendered every second while `running`. */
export function useElapsed(
  since: number | null,
  until: number | null,
  running: boolean,
  clockOffset = 0,
): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!running) return;
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, [running]);
  if (!since) return 0;
  return Math.max(0, Math.round(((until ?? now + clockOffset) - since) / 1000));
}

export function formatDuration(seconds: number): string {
  const m = Math.floor(seconds / 60);
  const s = Math.round(seconds % 60);
  return m ? `${m} min ${s.toString().padStart(2, "0")} s` : `${s} s`;
}
