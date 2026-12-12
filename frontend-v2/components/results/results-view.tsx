"use client";

// The Results page body: the values the knowledge graph copied from the paper's tables
// (GET /api/results-table, docs/design/results_table.md), with a filter, a best-only switch,
// CSV / Markdown / LaTeX downloads and a link to the Presentations page. There is no PPTX
// button here: a saved run's slides are loaded or generated on /presentations.

import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { Download, Loader2, Presentation, Search } from "lucide-react";

import { EmptyState, ErrorState, LoadingState } from "@/components/ui/states";
import { usePaper } from "@/context/paper-context";
import { StaleRunError, describeError } from "@/lib/api";
import { downloadUrl } from "@/lib/download";
import { paperFilename } from "@/lib/filenames";

import { CompareControl } from "./compare-control";
import { BestOnlyToggle } from "./best-only-toggle";
import {
  DOWNLOAD_FORMATS,
  countRows,
  downloadPath,
  filterTables,
  isMissingResults,
  parseResults,
  type DownloadFormat,
  type ResultsPayload,
} from "./model";
import { ResultsTable } from "./results-table";

type Loaded = { key: string; data: ResultsPayload } | { key: string; error: unknown };

const buttonClass =
  "inline-flex items-center gap-1.5 rounded-md border border-border bg-surface px-3 py-1.5 text-sm font-medium text-foreground hover:bg-surface-2 disabled:cursor-not-allowed disabled:opacity-50";

/** Keyed by run: switching papers starts with an empty filter and no stale download error. */
export function ResultsView() {
  const { runId } = usePaper();
  return <ResultsBody key={runId ?? "none"} />;
}

function ResultsBody() {
  const { runId, paper, identity, fetchRun } = usePaper();
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [reload, setReload] = useState(0);
  const [query, setQuery] = useState("");
  const [bestOnly, setBestOnly] = useState(false);
  const [saving, setSaving] = useState<DownloadFormat | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);

  const key = `${runId}:${reload}`;

  useEffect(() => {
    let current = true;
    fetchRun<unknown>("/api/results-table?format=json").then(
      (body) => {
        if (!current) return;
        const data = parseResults(body);
        setLoaded(
          data ? { key, data } : { key, error: new Error("The server answered with something that is not a results table.") },
        );
      },
      (error: unknown) => {
        // The selection changed mid-request: the effect re-runs for the new paper.
        if (current && !(error instanceof StaleRunError)) setLoaded({ key, error });
      },
    );
    return () => {
      current = false;
    };
  }, [key, fetchRun]);

  const current = loaded?.key === key ? loaded : null;
  const data = current && "data" in current ? current.data : null;
  const shown = useMemo(() => (data ? filterTables(data.tables, query, bestOnly) : []), [data, query, bestOnly]);

  const save = async ({ format, extension }: { format: DownloadFormat; extension: string }) => {
    if (!identity || saving) return;
    setSaving(format);
    setSaveError(null);
    try {
      await downloadUrl(downloadPath(format), paperFilename(paper, "results", extension), identity);
    } catch (error) {
      setSaveError(describeError(error));
    } finally {
      setSaving(null);
    }
  };

  if (current === null) return <LoadingState label="Loading reported results…" />;
  if ("error" in current) {
    if (isMissingResults(current.error))
      return (
        <EmptyState title="No results for this paper">
          {describeError(current.error)} Process the paper to build its knowledge graph first.
        </EmptyState>
      );
    return (
      <ErrorState
        error={current.error}
        onRetry={() => {
          setLoaded(null);
          setReload((n) => n + 1);
        }}
      />
    );
  }
  if (!data || data.count === 0)
    return (
      <EmptyState title="No results were extracted from this paper">
        The knowledge graph holds no scored values for it. Papers without result tables, or tables the parser could not read,
        look like this.
      </EmptyState>
    );

  const total = data.count;
  const visible = countRows(shown);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-2">
        <span className="mr-auto text-sm text-muted">
          {total} values from <span className="text-foreground">{data.paper || paper?.title || "the paper"}</span>
        </span>
        {DOWNLOAD_FORMATS.map((f) => (
          <button key={f.format} type="button" onClick={() => void save(f)} disabled={saving !== null} className={buttonClass}>
            {saving === f.format ? (
              <Loader2 aria-hidden className="h-4 w-4 animate-spin" />
            ) : (
              <Download aria-hidden className="h-4 w-4" />
            )}
            {f.label}
          </button>
        ))}
        <Link href="/presentations" className={buttonClass}>
          <Presentation aria-hidden className="h-4 w-4" /> Slides
        </Link>
      </div>

      {saveError && (
        <p role="alert" className="rounded-md border border-danger/40 bg-danger/10 px-3 py-2 text-sm text-danger">
          Could not download the results: {saveError}
        </p>
      )}

      <CompareControl />

      <div className="flex flex-wrap items-center gap-x-6 gap-y-3">
        <label className="flex min-w-0 flex-1 basis-64 items-center gap-2 rounded-md border border-border bg-surface px-3 py-1.5 text-sm focus-within:border-accent">
          <Search aria-hidden className="h-4 w-4 shrink-0 text-subtle" />
          <span className="sr-only">Filter results</span>
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter by model, metric, dataset or setting"
            className="w-full min-w-0 bg-transparent text-foreground placeholder:text-subtle focus-visible:outline-none"
          />
        </label>
        <BestOnlyToggle checked={bestOnly} onChange={setBestOnly} />
      </div>

      <p role="status" className="text-xs text-subtle">
        {visible === total ? `Showing all ${total} values.` : `Showing ${visible} of ${total} values.`}
      </p>

      {shown.length === 0 ? (
        <p className="rounded-sm border border-dashed border-border p-8 text-center text-sm text-muted">
          No rows match the filter.
        </p>
      ) : (
        <div className="space-y-6">
          {shown.map((table) => (
            <ResultsTable key={table.name} table={table} />
          ))}
        </div>
      )}
    </div>
  );
}
