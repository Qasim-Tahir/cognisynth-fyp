"use client";

// The selected paper at a glance: title, run, readiness. The shell's sidebar uses it.

import { AlertTriangle, Loader2 } from "lucide-react";

import { usePaper } from "@/context/paper-context";

export function PaperCard() {
  const { status, paper, error, pipelineRunning, refresh } = usePaper();

  return (
    <section aria-label="Selected paper" aria-live="polite" className="text-sm">
      {status === "loading" && (
        <p className="flex items-center gap-2 text-muted">
          <Loader2 aria-hidden className="h-4 w-4 animate-spin" /> Loading paper…
        </p>
      )}
      {status === "empty" && <p className="text-muted">No processed paper yet. Upload one to start.</p>}
      {status === "error" && error && (
        <div className="space-y-2">
          <p className="flex items-start gap-2 text-danger">
            <AlertTriangle aria-hidden className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{error.message}</span>
          </p>
          <button type="button" onClick={() => void refresh()} className="font-medium text-accent hover:underline">
            Retry
          </button>
        </div>
      )}
      {status === "ready" && paper && (
        <div className="space-y-1.5">
          <p className="line-clamp-4 font-serif text-[17px] leading-snug text-foreground">{paper.title}</p>
          <p className="text-xs text-subtle">
            Run <span className="font-mono" title={paper.run_id}>{paper.run_id.slice(0, 8)}</span>
          </p>
          {paper.research_complete === false && (
            <p className="text-xs text-warn">Partial summary: {paper.summary_fields ?? 0} of 11 fields</p>
          )}
          {paper.summary_completion?.reasons.map((reason) => (
            <p key={reason} className="text-xs text-muted">{reason}</p>
          ))}
        </div>
      )}
      {pipelineRunning && (
        <p className="mt-2 flex items-center gap-2 text-xs text-warn">
          <Loader2 aria-hidden className="h-3.5 w-3.5 animate-spin" /> A paper is being processed…
        </p>
      )}
    </section>
  );
}
