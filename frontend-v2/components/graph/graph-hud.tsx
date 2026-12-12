"use client";

// The graph screen: the 3-D graph with its toolbar and legend, the entity panel beside it (a
// full-width sheet below `md`), and the triples table as an overlay. Ported from
// frontend/components/cognisynth/graph-hud-screen.tsx; the decorative scan line is gone.
//
// The table is an overlay, not a replacement: force-graph binds its 3-D objects to the node and
// link objects, so a remounted graph given the same data finds the old (disposed) objects and
// draws nothing. Staying mounted also keeps the camera and the selection, and the overlay stays
// visible in full screen. While it is open the graph and panel are `inert`.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Maximize2, Minimize2, PanelRight, Scan, Table2, Unlink, ZoomIn, ZoomOut } from "lucide-react";

import { cn } from "@/lib/utils";

import { EntityPanel } from "./entity-panel";
import { ENTITY_TYPES, neighbourMap, type GraphData } from "./graph-model";
import { KnowledgeGraph, type GraphControls } from "./knowledge-graph";
import { EMPTY_HISTORY, backIndex, forwardIndex, moveTo, visit } from "./selection-history";
import { SpoTable } from "./spo-table";
import { countsByType, focusSet, linkedCount, searchMatches, unlinkedCount as countUnlinked, visibleSubset } from "./graph-view";

const toolbarButton =
  "inline-flex h-9 items-center justify-center gap-1.5 rounded-sm border border-border bg-surface/85 px-2.5 text-xs text-foreground sm:gap-2 sm:px-3 sm:text-sm backdrop-blur hover:border-accent/50 hover:text-accent";

export function GraphHud({ graphData }: { graphData: GraphData }) {
  const graphRef = useRef<GraphControls>(null);
  const rootRef = useRef<HTMLDivElement>(null);
  const searchRef = useRef<HTMLInputElement>(null);
  const tableButtonRef = useRef<HTMLButtonElement>(null);
  const tableWasOpen = useRef(false);

  const [query, setQuery] = useState("");
  const [showUnlinked, setShowUnlinked] = useState(false);
  const [showTable, setShowTable] = useState(false);
  const [sheetOpen, setSheetOpen] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  // Visited entities, for back / forward. `selectedId` is null when the selection is cleared.
  const [history, setHistory] = useState(EMPTY_HISTORY);
  const [selectedId, setSelectedId] = useState<string | null>(null);

  // Everything below that decides sizes, labels and search comes from the FULL graph.
  const neighbours = useMemo(() => neighbourMap(graphData), [graphData]);
  const unlinkedCount = useMemo(() => countUnlinked(graphData.nodes, neighbours), [graphData.nodes, neighbours]);
  const visibleData = useMemo(() => visibleSubset(graphData, neighbours, showUnlinked), [graphData, neighbours, showUnlinked]);
  const matches = useMemo(() => searchMatches(graphData.nodes, neighbours, query), [graphData.nodes, neighbours, query]);
  const focusIds = useMemo(() => focusSet(query, matches, selectedId, neighbours), [query, matches, selectedId, neighbours]);
  const counts = useMemo(() => countsByType(visibleData.nodes), [visibleData.nodes]);

  const showEntity = useCallback(
    (id: string) => {
      setSelectedId(id);
      setSheetOpen(true);
      if (!linkedCount(neighbours, id)) setShowUnlinked(true);
    },
    [neighbours],
  );

  const select = useCallback(
    (id: string) => {
      setQuery("");
      if (id === selectedId) {
        graphRef.current?.focusSelection();
        setSheetOpen(true);
        return;
      }
      setHistory((h) => visit(h, id));
      showEntity(id);
    },
    [selectedId, showEntity],
  );

  const clearSelection = useCallback(() => setSelectedId(null), []);

  // In the graph, clicking the selected entity again deselects it (the panel's lists re-focus it).
  const handleGraphClick = useCallback(
    (id: string) => (id === selectedId ? clearSelection() : select(id)),
    [selectedId, clearSelection, select],
  );

  const back = backIndex(history, selectedId !== null);
  const forward = forwardIndex(history);

  const goBack = useCallback(() => {
    if (back === null) return;
    setHistory((h) => moveTo(h, back));
    showEntity(history.stack[back]);
  }, [back, history.stack, showEntity]);

  const goForward = useCallback(() => {
    if (forward === null) return;
    setHistory((h) => moveTo(h, forward));
    showEntity(history.stack[forward]);
  }, [forward, history.stack, showEntity]);

  const toggleFullscreen = () => {
    if (document.fullscreenElement) void document.exitFullscreen().catch(() => {});
    else void rootRef.current?.requestFullscreen().catch(() => {});
  };

  useEffect(() => {
    const onChange = () => setIsFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener("fullscreenchange", onChange);
    return () => document.removeEventListener("fullscreenchange", onChange);
  }, []);

  // Focus follows the overlay: into the table when it opens, back to its button when it closes.
  useEffect(() => {
    if (!showTable && tableWasOpen.current) tableButtonRef.current?.focus();
    tableWasOpen.current = showTable;
  }, [showTable]);

  // Keyboard: / search, F fit all, Esc clear selection (or close the table), [ and ] back / forward.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey) return;
      const target = e.target instanceof Element ? e.target : null;
      // A citation popover's own Escape is not a graph shortcut.
      if (target?.closest("[role=dialog]")) return;
      // Escape closes the table even from its filter box; other keys leave typing alone.
      if (showTable) {
        if (e.key === "Escape") setShowTable(false);
        return;
      }
      if (target?.closest("input, textarea, select, [contenteditable=true]")) return;
      if (e.key === "/") {
        e.preventDefault();
        searchRef.current?.focus();
      } else if (e.key === "f" || e.key === "F") {
        graphRef.current?.fitAll();
      } else if (e.key === "Escape") {
        clearSelection();
      } else if (e.key === "[") {
        goBack();
      } else if (e.key === "]") {
        goForward();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [clearSelection, goBack, goForward, showTable]);

  return (
    <div ref={rootRef} className="theme-ink relative flex h-full w-full overflow-hidden rounded-sm border border-border bg-background">
      <div className="relative min-w-0 flex-1" inert={showTable}>
        <div className="absolute inset-0">
          <KnowledgeGraph
            apiRef={graphRef}
            graphData={visibleData}
            neighbours={neighbours}
            selectedId={selectedId}
            focusIds={focusIds}
            onSelect={handleGraphClick}
            onBackgroundClick={clearSelection}
          />
        </div>

        {/* One wrapping row, so its pieces never overlap. */}
        <div className="pointer-events-none absolute inset-x-3 top-3 z-20 flex flex-wrap items-start justify-between gap-2">
          <div className="pointer-events-auto flex flex-wrap items-center gap-2">
            <button type="button" onClick={() => graphRef.current?.fitAll()} title="Fit the whole graph (F)" className={toolbarButton}>
              <Scan aria-hidden className="h-4 w-4" /> Fit all
            </button>
            <button type="button" onClick={() => graphRef.current?.zoomIn()} aria-label="Zoom in" title="Zoom in" className={cn(toolbarButton, "w-9 px-0 sm:px-0")}>
              <ZoomIn aria-hidden className="h-4 w-4" />
            </button>
            <button type="button" onClick={() => graphRef.current?.zoomOut()} aria-label="Zoom out" title="Zoom out" className={cn(toolbarButton, "w-9 px-0 sm:px-0")}>
              <ZoomOut aria-hidden className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={toggleFullscreen}
              aria-label={isFullscreen ? "Exit full screen" : "Full screen"}
              title={isFullscreen ? "Exit full screen" : "Full screen"}
              className={cn(toolbarButton, "w-9 px-0 sm:px-0")}
            >
              {isFullscreen ? <Minimize2 aria-hidden className="h-4 w-4" /> : <Maximize2 aria-hidden className="h-4 w-4" />}
            </button>
            <div className="flex h-9 items-center gap-3 rounded-sm border border-border bg-surface/85 px-3 text-xs text-muted backdrop-blur max-sm:hidden" role="status">
              <span>
                <b className="text-accent">{visibleData.nodes.length}</b>
                {visibleData.nodes.length !== graphData.nodes.length && ` of ${graphData.nodes.length}`} entities
              </span>
              <span>
                <b className="text-ok">{graphData.links.length}</b> relations
              </span>
            </div>
          </div>
          <div className="pointer-events-auto flex flex-wrap items-center gap-2">
            {unlinkedCount > 0 && (
              <button
                type="button"
                onClick={() => setShowUnlinked((v) => !v)}
                aria-pressed={showUnlinked}
                title="Show entities that have no extracted relations"
                className={cn(toolbarButton, showUnlinked && "border-accent/60 bg-accent/10 text-accent")}
              >
                <Unlink aria-hidden className="h-4 w-4" /> Unlinked ({unlinkedCount})
              </button>
            )}
            <button ref={tableButtonRef} type="button" onClick={() => setShowTable(true)} className={cn(toolbarButton, "border-accent/30 text-accent")}>
              <Table2 aria-hidden className="h-4 w-4" /> Triples table
            </button>
            <button type="button" onClick={() => setSheetOpen(true)} className={cn(toolbarButton, "md:hidden")}>
              <PanelRight aria-hidden className="h-4 w-4" /> Entities
            </button>
          </div>
        </div>

        <div className="pointer-events-none absolute bottom-3 left-3 z-20">
          <ul className="grid grid-cols-2 gap-x-5 gap-y-1.5 rounded-sm border border-border bg-surface/90 px-4 py-3 backdrop-blur" aria-label="Legend">
            {ENTITY_TYPES.map((item) => (
              <li key={item.type} className="flex items-center justify-between gap-3 text-xs">
                <span className="flex items-center gap-2 text-foreground">
                  <span
                    aria-hidden
                    className="h-2.5 w-2.5 rounded-full"
                    style={{ backgroundColor: item.color, boxShadow: `0 0 8px ${item.color}` }}
                  />
                  {item.label}
                </span>
                <span className="text-subtle">{counts[item.type] || 0}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>

      <div
        inert={showTable}
        className={cn(
          "h-full md:shrink-0",
          // Below `md` the panel is a sheet over the whole graph, opened from the toolbar or by selecting an entity.
          "max-md:absolute max-md:inset-0 max-md:z-30",
          !sheetOpen && "max-md:hidden",
        )}
      >
        <EntityPanel
          graph={graphData}
          neighbours={neighbours}
          selectedId={selectedId}
          query={query}
          matches={matches}
          searchRef={searchRef}
          unlinkedCount={unlinkedCount}
          onQueryChange={setQuery}
          onSelect={select}
          onClear={clearSelection}
          canBack={back !== null}
          canForward={forward !== null}
          onBack={goBack}
          onForward={goForward}
          onShowGraph={() => setSheetOpen(false)}
        />
      </div>

      {showTable && (
        <div className="absolute inset-0 z-40 bg-background p-2 sm:p-4">
          <SpoTable data={graphData} onClose={() => setShowTable(false)} />
        </div>
      )}
    </div>
  );
}
