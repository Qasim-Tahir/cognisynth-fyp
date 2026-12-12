"use client";

// The raw subject-predicate-object triples behind the graph, filterable and exportable. Ported
// from frontend/components/cognisynth/spo-table.tsx. Differences: entity colours and labels are
// the legend's (graph-model.ts; the old table coloured v1 types), `count` is shown and exported,
// node lookups use a Map, and the CSV goes through lib/download.ts under the paper's name.

import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowRight, Download, Search, Database, X } from "lucide-react";

import { usePaper } from "@/context/paper-context";
import { downloadText } from "@/lib/download";
import { paperFilename } from "@/lib/filenames";

import type { GraphData } from "./graph-model";
import { filterSpo, paginate, spoCsv, spoRows } from "./spo";
import { TypeBadge } from "./type-badge";

const ghostButton =
  "rounded-md border border-border bg-surface-2 px-3 py-1.5 text-sm font-medium text-muted hover:text-foreground disabled:cursor-not-allowed disabled:opacity-50";

function End({ id, type, align }: { id: string; type: string; align: "left" | "right" }) {
  return (
    <div className={`flex flex-col gap-1 ${align === "right" ? "items-end text-right" : "items-start"}`}>
      <TypeBadge type={type} />
      <span className="break-words font-mono text-foreground">{id}</span>
    </div>
  );
}

export function SpoTable({ data, onClose }: { data: GraphData; onClose: () => void }) {
  const { paper } = usePaper();
  const [term, setTerm] = useState("");
  const [page, setPage] = useState(1);
  const section = useRef<HTMLElement>(null);

  // Keyboard users land in the table when it opens.
  useEffect(() => {
    section.current?.focus();
  }, []);

  const rows = useMemo(() => spoRows(data.nodes, data.links), [data]);
  const filtered = useMemo(() => filterSpo(rows, term), [rows, term]);
  const view = paginate(filtered, page);

  const exportCsv = () => {
    if (!filtered.length) return;
    // The BOM makes Excel read the file as UTF-8 (entity names include Greek letters).
    downloadText(`﻿${spoCsv(filtered)}`, paperFilename(paper, "knowledge graph triples", "csv"), "text/csv;charset=utf-8");
  };

  return (
    <section ref={section} tabIndex={-1} aria-label="Knowledge graph triples" className="flex focus:outline-none h-full w-full flex-col rounded-sm border border-border bg-surface shadow-2xl">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border p-3 sm:p-4">
        <div className="flex min-w-0 items-center gap-3">
          <Database aria-hidden className="h-5 w-5 shrink-0 text-accent" />
          <div className="min-w-0">
            <h2 className="text-base font-semibold text-foreground">Triples (subject, relation, object)</h2>
            <p className="text-xs text-muted" aria-live="polite">
              {filtered.length === rows.length ? `${rows.length} extracted relations` : `${filtered.length} of ${rows.length} relations`}
              {" · "}
              <span title="SCORED_ON is stored once per dataset and setting">Count = stored edges per triple</span>
            </p>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search aria-hidden className="absolute left-2.5 top-1/2 h-4 w-4 -translate-y-1/2 text-subtle" />
            <input
              type="search"
              aria-label="Filter relations"
              placeholder="Filter entities or relations…"
              value={term}
              onChange={(e) => {
                setTerm(e.target.value);
                setPage(1);
              }}
              className="h-9 w-56 rounded-md border border-border bg-background pl-8 pr-2 text-sm text-foreground placeholder:text-subtle focus:border-accent/60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/30"
            />
          </div>
          <button
            type="button"
            onClick={exportCsv}
            disabled={!filtered.length}
            className="inline-flex h-9 items-center gap-1.5 rounded-md bg-accent px-3 text-sm font-semibold text-accent-foreground hover:bg-accent/90 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <Download aria-hidden className="h-4 w-4" /> Export CSV
          </button>
          <button
            type="button"
            onClick={onClose}
            className="inline-flex h-9 items-center gap-1.5 rounded-md border border-border px-3 text-sm font-medium text-muted hover:text-foreground"
          >
            <X aria-hidden className="h-4 w-4" /> Back to graph
          </button>
        </div>
      </div>

      <div className="custom-scrollbar min-h-0 flex-1 overflow-auto">
        {filtered.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center gap-2 p-8 text-muted">
            <Database aria-hidden className="h-8 w-8 text-subtle" />
            <p>{rows.length ? "No relations match your filter." : "This graph has no extracted relations."}</p>
          </div>
        ) : (
          <table className="w-full min-w-[34rem] text-left text-sm text-muted">
            <thead className="sticky top-0 z-10 bg-surface text-xs text-subtle shadow-[0_1px_0_var(--border)]">
              <tr>
                <th scope="col" className="w-2/5 px-3 py-2 font-semibold">Subject</th>
                <th scope="col" className="w-1/5 px-3 py-2 text-center font-semibold">Relation</th>
                <th scope="col" className="w-2/5 px-3 py-2 text-right font-semibold">Object</th>
                <th scope="col" className="px-3 py-2 text-right font-semibold">Count</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border">
              {view.rows.map((row) => (
                <tr key={row.key} className="hover:bg-surface-2">
                  <td className="px-3 py-2">
                    <End id={row.subject.id} type={row.subject.type} align="left" />
                  </td>
                  <td className="px-3 py-2 text-center">
                    <div className="flex flex-col items-center gap-0.5 text-accent">
                      <span className="rounded-full border border-accent/20 bg-accent/10 px-2.5 py-0.5 text-xs font-semibold">
                        {row.predicate.replace(/_/g, " ")}
                      </span>
                      <ArrowRight aria-hidden className="h-4 w-4 opacity-60" />
                    </div>
                  </td>
                  <td className="px-3 py-2">
                    <End id={row.object.id} type={row.object.type} align="right" />
                  </td>
                  <td className="px-3 py-2 text-right tabular-nums">{row.count}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      {filtered.length > 0 && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border px-3 py-2 sm:px-4">
          <p className="text-xs text-muted">
            Showing <b className="text-foreground">{view.from}</b> to <b className="text-foreground">{view.to}</b> of{" "}
            <b className="text-accent">{filtered.length}</b>
          </p>
          <div className="flex items-center gap-2">
            <button type="button" className={ghostButton} onClick={() => setPage(view.page - 1)} disabled={view.page <= 1}>
              Previous
            </button>
            <span className="px-2 text-xs text-muted">
              Page {view.page} of {view.totalPages}
            </span>
            <button type="button" className={ghostButton} onClick={() => setPage(view.page + 1)} disabled={view.page >= view.totalPages}>
              Next
            </button>
          </div>
        </div>
      )}
    </section>
  );
}
