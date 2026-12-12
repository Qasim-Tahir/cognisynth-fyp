"use client";

// "Change paper": lists the saved runs (usePaper().library), filters them as you type and
// switches this tab to the one you pick. Attempts the server can't serve (running, failed,
// corrupt) sit in a collapsed list with the server's reason. Escape closes the panel and
// returns focus to the button.

import { useEffect, useId, useMemo, useRef, useState } from "react";
import { Check, ChevronDown, Search } from "lucide-react";

import { usePaper } from "@/context/paper-context";
import type { SavedPaper } from "@/lib/api";
import { sameRun } from "@/lib/run-selection";
import { cn } from "@/lib/utils";

import { filterPapers, formatDate, paperName } from "./paper-list";

export function PaperSwitcher() {
  const { library, unavailable, identity, status, select } = usePaper();
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [switching, setSwitching] = useState<string | null>(null);
  const rootRef = useRef<HTMLDivElement>(null);
  const buttonRef = useRef<HTMLButtonElement>(null);
  const searchRef = useRef<HTMLInputElement>(null);
  const panelId = useId();
  const matches = useMemo(() => filterPapers(library, query), [library, query]);

  useEffect(() => {
    if (open) searchRef.current?.focus();
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (event: PointerEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener("pointerdown", onPointerDown);
    return () => document.removeEventListener("pointerdown", onPointerDown);
  }, [open]);

  if (library.length === 0 && unavailable.length === 0) return null;

  const close = (returnFocus: boolean) => {
    setOpen(false);
    setQuery("");
    if (returnFocus) buttonRef.current?.focus();
  };

  // After a failed switch the store keeps the old identity with status "error": that paper is
  // not loaded, so picking it must call select() to get back to it.
  const isCurrent = (paper: SavedPaper) => status === "ready" && sameRun(paper, identity);

  const choose = async (paper: SavedPaper) => {
    if (isCurrent(paper)) return close(true);
    setSwitching(paper.run_id);
    try {
      await select({ run_id: paper.run_id, paper_sha256: paper.paper_sha256 });
    } finally {
      setSwitching(null);
      close(true);
    }
  };

  return (
    <div
      ref={rootRef}
      onKeyDown={(event) => {
        if (event.key === "Escape" && open) {
          event.preventDefault(); // tells the drawer around it to stay open
          close(true);
        }
      }}
    >
      <button
        ref={buttonRef}
        type="button"
        aria-expanded={open}
        aria-controls={open ? panelId : undefined}
        onClick={() => (open ? close(false) : setOpen(true))}
        className="flex w-full items-center justify-between gap-2 rounded-md border border-border px-3 py-1.5 text-sm font-medium text-foreground hover:bg-surface-2"
      >
        <span>
          Change paper <span className="font-normal text-subtle">({library.length})</span>
        </span>
        <ChevronDown aria-hidden className={cn("h-4 w-4 text-subtle transition-transform", open && "rotate-180")} />
      </button>

      {open && (
        <div id={panelId} role="group" aria-label="Saved papers" className="mt-2 space-y-2 rounded-sm border border-border bg-surface-2 p-2">
          <div className="relative">
            <Search aria-hidden className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-subtle" />
            <input
              ref={searchRef}
              type="search"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              aria-label="Search saved papers"
              placeholder="Search papers"
              className="w-full rounded-md border border-border bg-surface py-1.5 pl-8 pr-2 text-sm text-foreground placeholder:text-subtle"
            />
          </div>

          {matches.length === 0 ? (
            <p className="px-1 py-2 text-sm text-muted">{library.length === 0 ? "No saved papers yet." : "No paper matches that search."}</p>
          ) : (
            <ul className="custom-scrollbar max-h-64 space-y-1 overflow-y-auto">
              {matches.map((paper) => {
                const current = isCurrent(paper);
                const date = formatDate(paper.completed_at);
                return (
                  <li key={paper.run_id}>
                    <button
                      type="button"
                      onClick={() => void choose(paper)}
                      disabled={switching !== null}
                      aria-current={current ? "true" : undefined}
                      className={cn(
                        "flex w-full items-start gap-2 rounded-md px-2 py-1.5 text-left text-sm hover:bg-surface disabled:opacity-60",
                        current && "bg-surface",
                      )}
                    >
                      <Check aria-hidden className={cn("mt-0.5 h-4 w-4 shrink-0", current ? "text-accent" : "invisible")} />
                      <span className="min-w-0">
                        <span className="line-clamp-2 font-medium text-foreground">{paperName(paper)}</span>
                        <span className="block text-xs text-subtle">
                          {date && `${date} · `}
                          <span className="font-mono">run {paper.run_id.slice(0, 8)}</span>
                          {paper.research_complete === false && <span className="text-warn"> · partial summary</span>}
                          {switching === paper.run_id && " · switching…"}
                        </span>
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          )}

          {unavailable.length > 0 && (
            <details className="rounded-md border border-border bg-surface px-2 py-1.5 text-xs text-muted">
              <summary className="cursor-pointer select-none">
                {unavailable.length} unavailable {unavailable.length === 1 ? "attempt" : "attempts"}
              </summary>
              <ul className="mt-2 space-y-2">
                {unavailable.map((attempt) => (
                  <li key={attempt.run_id} className="min-w-0">
                    <span className="break-words font-medium text-foreground">{attempt.original_filename || `run ${attempt.run_id.slice(0, 8)}`}</span>{" "}
                    <span className="text-subtle">({attempt.status})</span>
                    <span className="block break-words">{attempt.reason}</span>
                  </li>
                ))}
              </ul>
            </details>
          )}
        </div>
      )}
    </div>
  );
}
