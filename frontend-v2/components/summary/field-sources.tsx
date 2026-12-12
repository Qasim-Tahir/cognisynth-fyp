"use client";

// The "Sources" row under a summary field's heading: one citation chip per chunk the answer
// was written from, plus the count of knowledge-graph facts it used. Ported from FieldSources
// in frontend/components/cognisynth/sources.tsx, on the v2 CitationChip (the passage comes
// from the selected run only).

import { CitationChip } from "@/components/sources/citation-chip";

import { sourceLabel, sourceTitle, type FieldEvidence } from "./sources";

export function FieldSources({ evidence }: { evidence: FieldEvidence }) {
  const { sources, graphFacts, rowRepaired } = evidence;
  if (!sources.length && !graphFacts) return null;
  return (
    <div className="-mt-1 mb-4 flex flex-wrap items-center gap-x-1.5 gap-y-1 font-sans text-[13px] text-subtle">
      <span className="mr-0.5">Sources</span>
      {sources.map((source) => (
        <CitationChip key={source.chunk} chunkId={source.chunk} label={sourceLabel(source)} title={sourceTitle(source)} />
      ))}
      {graphFacts > 0 && (
        <span className="ml-1" title="Facts read from the knowledge graph">
          and {graphFacts} fact{graphFacts > 1 ? "s" : ""} from the graph
        </span>
      )}
      {rowRepaired && (
        <span
          className="ml-1 text-warn"
          title="A number was attached to the wrong table row; the answer was rewritten and re-checked"
        >
          (a table row was corrected)
        </span>
      )}
    </div>
  );
}
