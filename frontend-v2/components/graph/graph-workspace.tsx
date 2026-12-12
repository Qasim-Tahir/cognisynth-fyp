"use client";

// The Knowledge graph page body. A saved run always carries its graph, so there is no build
// step and no "was a graph built" flag: GET /api/graph-data answers from the run's archive
// (saved_runs.js), pinned by fetchRun. Failures say what failed (server unreachable, or the
// server's own message) and can be retried; an empty graph gets its own state.

import { useEffect, useState } from "react";

import { usePaper } from "@/context/paper-context";
import { StaleRunError } from "@/lib/api";
import { EmptyState, ErrorState, LoadingState } from "@/components/ui/states";

import { parseGraph, type ParsedGraph } from "./graph-data";
import { GraphHud } from "./graph-hud";

type Result = { key: string; graph: ParsedGraph } | { key: string; error: unknown };

export function GraphWorkspace() {
  const { runId, fetchRun } = usePaper();
  const [reload, setReload] = useState(0);
  const [result, setResult] = useState<Result | null>(null);
  const key = `${runId}:${reload}`;

  useEffect(() => {
    let current = true;
    fetchRun<unknown>("/api/graph-data").then(
      (raw) => {
        if (!current) return;
        const graph = parseGraph(raw);
        setResult(graph ? { key, graph } : { key, error: new Error("The server answered with something that is not a knowledge graph.") });
      },
      (error: unknown) => {
        // The selection changed mid-request: the effect re-runs for the new paper.
        if (current && !(error instanceof StaleRunError)) setResult({ key, error });
      },
    );
    return () => {
      current = false;
    };
  }, [key, fetchRun]);

  const current = result?.key === key ? result : null;
  if (!current) return <LoadingState label="Loading the knowledge graph…" />;
  if ("error" in current) {
    return <ErrorState error={current.error} title="Could not load the knowledge graph" onRetry={() => setReload((n) => n + 1)} />;
  }

  const { data, droppedLinks } = current.graph;
  if (data.nodes.length === 0) {
    return (
      <EmptyState title="This paper's graph has no entities">
        The graph stage found nothing to extract from this paper, so there is nothing to draw.
      </EmptyState>
    );
  }

  return (
    <div>
      {droppedLinks > 0 && (
        <p className="mb-2 text-xs text-warn" role="status">
          {droppedLinks} relation{droppedLinks === 1 ? " was" : "s were"} left out because an end is not a listed entity.
        </p>
      )}
      {/* Keyed by run: a new paper starts with no selection, history or search. */}
      <div key={runId} className="h-[max(34rem,calc(100dvh-13rem))]">
        <GraphHud graphData={data} />
      </div>
    </div>
  );
}
