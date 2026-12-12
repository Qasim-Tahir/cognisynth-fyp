import { CitationChip } from "@/components/sources/citation-chip";
import type { ResultEvidence } from "./evidence";

export function ResultSources({ chunks }: { chunks: string[] }) {
  return <div className="mt-2 flex flex-wrap gap-1.5">{[...new Set(chunks)].map(chunk =>
    <CitationChip key={chunk} chunkId={chunk} label="Source" title={`Supporting passage: ${chunk}`} />)}
    {chunks.length === 0 && <span className="text-xs text-subtle">No source passage was recorded.</span>}</div>;
}
export function EvidenceCards({ facts }: { facts: ResultEvidence[] }) {
  if (!facts.length) return null;
  return <details className="mt-3 border-t border-border pt-3">
    <summary className="cursor-pointer text-sm font-medium text-accent">Reported values and computed results ({facts.length})</summary>
    <div className="mt-3 grid gap-3">{facts.map((f, i) => <article key={`${f.label}:${i}`} className="rounded-sm border border-border px-3 py-2">
      <h3 className="text-sm font-semibold">{f.kind === "row" ? f.model || "Reported value" : f.kind === "comparison" ? "Computed comparison" : "Computed ablation"}</h3>
      {f.metric && <p className="mt-1 text-xs text-muted">{[f.metric, f.dataset, f.setting].filter(Boolean).join(" · ")}</p>}
      <p className="mt-1 whitespace-pre-wrap break-words text-sm leading-relaxed">{f.display_warning || f.text}</p>
      {f.conflicts.length > 0 && <p className="mt-2 text-xs text-danger">Conflicting observations: {f.conflicts.join("; ")}</p>}
      <ResultSources chunks={f.source_chunks} />
    </article>)}</div>
  </details>;
}
