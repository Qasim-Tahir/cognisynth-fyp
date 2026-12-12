"use client";

// The selected paper for this tab. Pages read the summary, manuscript and identity from
// here and make every artifact request through `fetchRun` / `runUrl`, which pin it to the
// selected run (runId + paperSha256). Nothing is read from sessionStorage, so a new tab
// shows the same paper instead of "No Summary Available". The logic lives in
// lib/paper-store.ts; identity contract: docs/design/saved_runs.md.

import { createContext, useContext, useEffect, useMemo, useState, useSyncExternalStore } from "react";

import { fetchJson, type FetchOptions, type RunIdentity } from "@/lib/api";
import { INITIAL_PAPER_STATE, PaperStore, type PaperState } from "@/lib/paper-store";
import { readSelectedRun, writeSelectedRun } from "@/lib/run-storage";

export type { PaperState, PaperStatus } from "@/lib/paper-store";

export interface PaperContextValue extends PaperState {
  /** Switch this tab to another saved run. */
  select: (identity: RunIdentity) => Promise<void>;
  /** Retry the last pick, or re-read the current paper. */
  refresh: () => Promise<void>;
  /** Hide the stale banner without switching. */
  dismissNewer: () => void;
  /** Mark a pipeline run as started or finished by this tab (the upload page calls it). */
  setPipelineRunning: (running: boolean) => void;
  /** JSON from an artifact route, pinned to the selected run. Throws StaleRunError if the selection changes first. */
  fetchRun: <T>(path: string, init?: FetchOptions) => Promise<T>;
  /** Absolute URL pinned to the selected run, or null while no run is ready. */
  runUrl: (path: string) => string | null;
}

const PaperContext = createContext<PaperContextValue | null>(null);

const PIPELINE_POLL_MS = 5000;

export function PaperProvider({ children }: { children: React.ReactNode }) {
  const [store] = useState(
    () => new PaperStore({ fetchJson, readSelected: readSelectedRun, writeSelected: writeSelectedRun }),
  );
  const state = useSyncExternalStore(store.subscribe, store.getState, () => INITIAL_PAPER_STATE);

  useEffect(() => {
    // The first load runs after mount; it only updates the store once its requests resolve.
    const first = window.setTimeout(() => void store.load(), 0);
    const onFocus = () => void store.recheck();
    window.addEventListener("focus", onFocus);
    return () => {
      window.clearTimeout(first);
      window.removeEventListener("focus", onFocus);
    };
  }, [store]);

  // While a pipeline runs (here or in another tab), re-check until it has finished.
  useEffect(() => {
    if (!state.pipelineRunning) return;
    const timer = window.setInterval(() => void store.pollPipeline(), PIPELINE_POLL_MS);
    return () => window.clearInterval(timer);
  }, [state.pipelineRunning, store]);

  const value = useMemo<PaperContextValue>(
    () => ({
      ...state,
      select: store.select,
      refresh: store.refresh,
      dismissNewer: store.dismissNewer,
      setPipelineRunning: store.setPipelineRunning,
      fetchRun: store.fetchRun,
      runUrl: store.runUrl,
    }),
    [state, store],
  );

  return <PaperContext.Provider value={value}>{children}</PaperContext.Provider>;
}

export function usePaper(): PaperContextValue {
  const value = useContext(PaperContext);
  if (!value) throw new Error("usePaper() must be used inside <PaperProvider>.");
  return value;
}
