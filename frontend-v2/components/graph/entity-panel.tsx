"use client";

// The side panel: search, an overview (most connected entities), and the selected entity's
// relations, evidence chips and SCORED_ON scores. Ported from
// frontend/components/cognisynth/graph-entity-panel.tsx. Evidence chips are the shared
// CitationChip, pinned to the selected run; the entity's evidence is read with fetchRun.

import { useEffect, useMemo, useState, type RefObject } from "react";
import { ArrowLeft, ArrowRight, Network, Search, X } from "lucide-react";

import { usePaper } from "@/context/paper-context";
import { StaleRunError, describeError } from "@/lib/api";
import { CitationChip } from "@/components/sources/citation-chip";

import {
  evidenceByTriple,
  evidenceKey,
  parseEntityDetails,
  scoreGroups,
  sourceChips,
  type EntityDetails,
  type EntityRelation,
} from "./entity-details";
import { relLabel, typeColor, typeLabel, type GraphData, type GraphNode } from "./graph-model";
import { linkedCount, mostConnected, nodeIndex, relationGroups } from "./graph-view";
import { TypeDot } from "./type-badge";

interface EntityPanelProps {
  graph: GraphData;
  /** Neighbours in the full graph. */
  neighbours: Map<string, Set<string>>;
  selectedId: string | null;
  query: string;
  matches: GraphNode[];
  searchRef: RefObject<HTMLInputElement | null>;
  unlinkedCount: number;
  onQueryChange: (query: string) => void;
  onSelect: (nodeId: string) => void;
  onClear: () => void;
  canBack: boolean;
  canForward: boolean;
  onBack: () => void;
  onForward: () => void;
  /** Small screens show this panel as a sheet over the graph; this returns to the graph. */
  onShowGraph: () => void;
}

const iconButton =
  "rounded p-1.5 text-muted hover:bg-surface-2 hover:text-foreground disabled:opacity-30 disabled:hover:bg-transparent";

function EntityButton({ node, detail, onSelect }: { node: GraphNode | undefined; detail?: string; onSelect: (id: string) => void }) {
  if (!node) return null;
  return (
    <button
      type="button"
      onClick={() => onSelect(node.id)}
      className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-sm text-foreground transition-colors hover:bg-accent/10"
    >
      <TypeDot type={node.type} />
      <span className="min-w-0 flex-1 truncate">{node.id}</span>
      {detail && <span className="shrink-0 text-xs text-subtle">{detail}</span>}
    </button>
  );
}

function SectionTitle({ children }: { children: React.ReactNode }) {
  return <h4 className="mb-1 mt-4 text-xs font-semibold text-subtle">{children}</h4>;
}

function Chips({ rows, limit }: { rows: EntityRelation[]; limit: number }) {
  return (
    <>
      {sourceChips(rows, limit).map(({ chunk, label }) => (
        <CitationChip key={chunk} chunkId={chunk} label={label} />
      ))}
    </>
  );
}

type DetailsResult = { key: string; details: EntityDetails } | { key: string; error: string };

/**
 * The selected entity's evidence from the server. Stale answers (another entity, another paper)
 * are dropped. `retry` asks again after a failure; opening the entity afresh also asks again,
 * because the request is keyed by entity and attempt.
 */
function useEntityDetails(selectedId: string | null) {
  const { fetchRun } = usePaper();
  // Attempts are counted per entity, so another entity always starts at 0.
  const [retries, setRetries] = useState<{ id: string | null; n: number }>({ id: null, n: 0 });
  const attempt = retries.id === selectedId ? retries.n : 0;
  const [result, setResult] = useState<DetailsResult | null>(null);
  const key = `${selectedId}:${attempt}`;

  useEffect(() => {
    if (!selectedId) return;
    let alive = true;
    fetchRun<unknown>(`/api/entity/${encodeURIComponent(selectedId)}`).then(
      (raw) => {
        if (!alive) return;
        const details = parseEntityDetails(raw);
        setResult(details ? { key, details } : { key, error: "The server's answer was not an entity record." });
      },
      (error: unknown) => {
        if (alive && !(error instanceof StaleRunError)) setResult({ key, error: describeError(error) });
      },
    );
    return () => {
      alive = false;
    };
  }, [selectedId, key, fetchRun]);

  const current = result && result.key === key ? result : null;
  return {
    loading: selectedId !== null && current === null,
    details: current && "details" in current ? current.details : null,
    error: current && "error" in current ? current.error : null,
    retry: () => setRetries({ id: selectedId, n: attempt + 1 }),
  };
}

export function EntityPanel({
  graph,
  neighbours,
  selectedId,
  query,
  matches,
  searchRef,
  unlinkedCount,
  onQueryChange,
  onSelect,
  onClear,
  canBack,
  canForward,
  onBack,
  onForward,
  onShowGraph,
}: EntityPanelProps) {
  const nodesById = useMemo(() => nodeIndex(graph.nodes), [graph.nodes]);
  const selected = selectedId ? nodesById.get(selectedId) : undefined;
  const { details, error, loading, retry } = useEntityDetails(selected ? selectedId : null);

  const groups = useMemo(() => relationGroups(graph.links, selectedId), [graph.links, selectedId]);
  const evidence = useMemo(() => evidenceByTriple(details), [details]);
  const scores = useMemo(() => scoreGroups(details), [details]);
  const hubs = useMemo(() => mostConnected(graph.nodes, neighbours), [graph.nodes, neighbours]);

  return (
    <aside aria-label="Entities" className="flex h-full w-full flex-col border-border bg-surface md:w-[360px] md:border-l">
      <div className="flex items-center gap-2 border-b border-border p-3">
        <button
          type="button"
          onClick={onShowGraph}
          className="inline-flex h-10 shrink-0 items-center gap-1.5 rounded-sm border border-border px-3 text-sm text-muted hover:text-foreground md:hidden"
        >
          <Network aria-hidden className="h-4 w-4" /> Graph
        </button>
        <div className="relative flex min-w-0 flex-1 items-center">
          <Search aria-hidden className="absolute left-3 h-4 w-4 text-subtle" />
          <input
            ref={searchRef}
            type="text"
            aria-label="Search entities and aliases"
            placeholder="Search entities and aliases…"
            value={query}
            onChange={(e) => onQueryChange(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && matches[0]) {
                onSelect(matches[0].id);
              } else if (e.key === "Escape") {
                if (query) onQueryChange("");
                else e.currentTarget.blur();
                e.stopPropagation();
              }
            }}
            className="h-10 w-full rounded-sm border border-border bg-background pl-9 pr-9 text-sm text-foreground placeholder:text-subtle focus:border-accent/60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/30"
          />
          {query ? (
            <button
              type="button"
              onClick={() => onQueryChange("")}
              className="absolute right-2 rounded p-1 text-subtle hover:bg-surface-2 hover:text-foreground"
              aria-label="Clear search"
            >
              <X aria-hidden className="h-4 w-4" />
            </button>
          ) : (
            <kbd aria-hidden className="absolute right-3 hidden rounded border border-border px-1.5 text-xs text-subtle md:block">
              /
            </kbd>
          )}
        </div>
      </div>

      <div className="custom-scrollbar min-h-0 flex-1 overflow-y-auto p-4">
        {query ? (
          <div>
            <p className="mb-2 text-xs text-subtle" role="status">
              {matches.length ? `${matches.length} match${matches.length === 1 ? "" : "es"} · Enter opens the first` : "No entity matches."}
            </p>
            {matches.map((n) => {
              const count = linkedCount(neighbours, n.id);
              return <EntityButton key={n.id} node={n} detail={count ? `${count} linked` : "unlinked"} onSelect={onSelect} />;
            })}
          </div>
        ) : selected ? (
          <div>
            <div className="mb-3 flex items-center gap-1">
              <button type="button" onClick={onBack} disabled={!canBack} className={iconButton} aria-label="Previous entity" title="Previous entity ([)">
                <ArrowLeft aria-hidden className="h-4 w-4" />
              </button>
              <button type="button" onClick={onForward} disabled={!canForward} className={iconButton} aria-label="Next entity" title="Next entity (])">
                <ArrowRight aria-hidden className="h-4 w-4" />
              </button>
              <span className="flex-1" />
              <button
                type="button"
                onClick={onClear}
                className="flex items-center gap-1 rounded px-2 py-1 text-xs text-muted hover:bg-surface-2 hover:text-foreground"
                title="Clear selection (Esc, or click empty space)"
              >
                <X aria-hidden className="h-3.5 w-3.5" /> Close
              </button>
            </div>

            <div className="flex items-center gap-2">
              <TypeDot type={selected.type} />
              <span className="text-xs font-medium" style={{ color: typeColor(selected.type) }}>
                {typeLabel(selected.type)}
              </span>
            </div>
            <h3 className="mt-1 break-words text-lg font-semibold text-foreground">{selected.id}</h3>
            <p className="mt-1 text-xs text-muted">
              {selected.mentions ?? 0} mention{selected.mentions === 1 ? "" : "s"} in the paper · {linkedCount(neighbours, selected.id)} linked
              entities
            </p>
            {!!selected.aliases?.length && (
              <p className="mt-2 text-xs text-muted">
                <span className="text-subtle">Also: </span>
                {selected.aliases.join(", ")}
              </p>
            )}

            {groups.length === 0 && <p className="mt-4 text-sm text-muted">No relations were extracted for this entity.</p>}
            {groups.map((g) => (
              <div key={`${g.dir}|${g.rel}`}>
                <SectionTitle>{g.dir === "out" ? `${relLabel(g.rel)} →` : `← ${relLabel(g.rel)}`}</SectionTitle>
                {g.items.map((item) => (
                  <div key={item.id} className="flex items-center gap-1">
                    <div className="min-w-0 flex-1">
                      <EntityButton node={nodesById.get(item.id)} detail={item.count > 1 ? `×${item.count}` : undefined} onSelect={onSelect} />
                    </div>
                    {g.rel !== "SCORED_ON" && (
                      <div className="flex shrink-0 gap-1">
                        <Chips rows={evidence.get(evidenceKey(g.dir, g.rel, item.id)) ?? []} limit={2} />
                      </div>
                    )}
                  </div>
                ))}
              </div>
            ))}

            {scores.length > 0 && <SectionTitle>Scores</SectionTitle>}
            {scores.map(({ other, rows }) => {
              const better = rows[0]?.higher_is_better;
              return (
                <details key={other} open={scores.length === 1 || rows.length <= 8} className="mb-2 rounded-md border border-border">
                  <summary className="cursor-pointer select-none px-2 py-1.5 text-sm text-foreground">
                    {other} <span className="text-xs text-subtle">· {rows.length} value{rows.length === 1 ? "" : "s"}</span>
                    {better === "yes" && <span className="ml-1 text-xs text-subtle">(higher is better)</span>}
                    {better === "no" && <span className="ml-1 text-xs text-subtle">(lower is better)</span>}
                  </summary>
                  <table className="w-full text-xs">
                    <tbody>
                      {rows.map((r, i) => (
                        <tr key={i} className="border-t border-border align-top">
                          <td className="px-2 py-1 text-muted">
                            {r.dir === "in" && <div className="text-foreground">{r.other}</div>}
                            {[r.dataset, r.setting].filter(Boolean).join(" · ") || r.table || "—"}
                          </td>
                          <td className="whitespace-nowrap px-1 py-1 text-right tabular-nums text-foreground">{r.value}</td>
                          <td className="whitespace-nowrap px-2 py-1 text-right">
                            <Chips rows={[r]} limit={1} />
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </details>
              );
            })}
            {loading && (
              <p className="mt-4 text-xs text-subtle" role="status">
                Loading the evidence…
              </p>
            )}
            {error && (
              <p className="mt-4 text-xs text-warn" role="alert">
                Could not load the evidence for this entity: {error}{" "}
                <button type="button" onClick={retry} className="rounded font-semibold text-accent underline underline-offset-2">
                  Retry
                </button>
              </p>
            )}
          </div>
        ) : (
          <div>
            <p className="text-sm text-muted">Click an entity in the graph, or search, to see its relations and the passages they came from.</p>
            <SectionTitle>Most connected</SectionTitle>
            {hubs.map(({ node, count }) => (
              <EntityButton key={node.id} node={node} detail={`${count} linked`} onSelect={onSelect} />
            ))}
            {unlinkedCount > 0 && (
              <p className="mt-3 text-xs text-subtle">
                {unlinkedCount} entities have no extracted relations. They are hidden in the graph unless you turn on “Unlinked”, but search still
                finds them.
              </p>
            )}
            <SectionTitle>Keyboard</SectionTitle>
            <ul className="space-y-1 text-xs text-muted">
              <li>
                <kbd className="text-accent">/</kbd> search · <kbd className="text-accent">Esc</kbd> or click empty space to clear the selection
              </li>
              <li>
                <kbd className="text-accent">F</kbd> fit the whole graph · <kbd className="text-accent">[</kbd> <kbd className="text-accent">]</kbd>{" "}
                previous / next entity
              </li>
              <li>Drag to rotate · scroll to zoom · right-drag to pan</li>
            </ul>
          </div>
        )}
      </div>
    </aside>
  );
}
