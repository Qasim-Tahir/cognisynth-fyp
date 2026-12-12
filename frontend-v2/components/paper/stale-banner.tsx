"use client";

// Shown when the live pipeline finished a paper after this tab chose its own. The tab
// never switches by itself: whatever the reader is looking at stays consistent.

import { RefreshCw, X } from "lucide-react";

import { usePaper } from "@/context/paper-context";

export function StaleBanner() {
  const { newerRun, select, dismissNewer } = usePaper();
  if (!newerRun) return null;
  return (
    <div
      role="status"
      className="flex flex-wrap items-center gap-3 border-b border-border bg-surface-2 px-4 py-2 text-sm text-muted"
    >
      <span className="min-w-0 flex-1">
        A new paper was processed: <span className="font-medium text-foreground">{newerRun.title}</span>.
      </span>
      <button
        type="button"
        onClick={() => void select(newerRun)}
        className="inline-flex items-center gap-1.5 rounded-md border border-accent/40 px-2.5 py-1 font-medium text-accent hover:bg-accent/10 focus-visible:outline-2 focus-visible:outline-accent"
      >
        <RefreshCw aria-hidden className="h-3.5 w-3.5" />
        Switch to it
      </button>
      <button
        type="button"
        onClick={dismissNewer}
        aria-label="Keep the current paper"
        className="rounded-md p-1 text-subtle hover:text-foreground focus-visible:outline-2 focus-visible:outline-accent"
      >
        <X aria-hidden className="h-4 w-4" />
      </button>
    </div>
  );
}
