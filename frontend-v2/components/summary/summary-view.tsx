"use client";

// The summary text through PaperMarkdown, with each field's source chips under its heading,
// beside a contents rail of its sections and fields (ContentsLayout, shared with the manuscript).
// The sources come from their own request: while it loads, or if it fails, the text is
// already on screen, and a note says what is missing.

import { useCallback, useEffect, useState } from "react";

import { ContentsLayout } from "@/components/manuscript/contents-layout";
import { PaperMarkdown, type HeadingEntry } from "@/components/markdown/paper-markdown";
import { EmptyState } from "@/components/ui/states";
import { usePaper } from "@/context/paper-context";
import { StaleRunError, describeError } from "@/lib/api";

import { FieldSources } from "./field-sources";
import { findFieldEvidence, parseSummarySources, type SummarySources } from "./sources";

type SourcesState = { runId: string } & ({ sources: SummarySources } | { error: unknown });

export function SummaryView() {
  const { paper, runId, summary, fetchRun } = usePaper();
  const [loaded, setLoaded] = useState<SourcesState | null>(null);
  // `setHeadings` is stable, so PaperMarkdown's effect runs only when the text changes.
  const [headings, setHeadings] = useState<HeadingEntry[]>([]);

  useEffect(() => {
    if (!runId) return;
    let alive = true;
    fetchRun<unknown>("/api/summary-sources")
      .then((raw) => {
        if (alive) setLoaded({ runId, sources: parseSummarySources(raw) });
      })
      .catch((error: unknown) => {
        if (alive && !(error instanceof StaleRunError)) setLoaded({ runId, error });
      });
    return () => {
      alive = false;
    };
  }, [runId, fetchRun]);

  // A result for another run (the tab switched papers) counts as "not loaded yet".
  const current = loaded && loaded.runId === runId ? loaded : null;
  const sources = current && "sources" in current ? current.sources : null;

  // Stable between renders unless the sources change, so the markdown tree isn't redone for nothing.
  const renderHeadingExtra = useCallback(
    (heading: HeadingEntry) => {
      if (heading.level !== 3) return null;
      const evidence = findFieldEvidence(sources, heading.text);
      return evidence ? <FieldSources evidence={evidence} /> : null;
    },
    [sources],
  );

  if (paper?.capabilities?.summary === false || !summary.trim()) {
    return (
      <EmptyState title="No summary saved for this run">
        The summary stage did not produce text for this paper. Pick another paper, or process it again from Upload.
      </EmptyState>
    );
  }

  return (
    <ContentsLayout headings={headings} id="summary">
      {!current && (
        <p role="status" className="mb-4 text-xs text-subtle">
          Loading source references…
        </p>
      )}
      {current && "error" in current && (
        <p className="mb-4 rounded-md border border-border bg-surface-2 px-3 py-2 text-xs text-muted">
          Source references are unavailable for this run ({describeError(current.error)}). The summary text below is complete.
        </p>
      )}
      <PaperMarkdown markdown={summary} variant="summary" renderHeadingExtra={renderHeadingExtra} onHeadings={setHeadings} />
    </ContentsLayout>
  );
}
