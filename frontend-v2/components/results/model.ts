// The Results page's data: GET /api/results-table?format=json, read defensively, and the
// pure filter the toolbar applies (docs/design/results_table.md).

export interface ResultRow {
  model: string;
  metric: string;
  dataset: string;
  setting: string;
  value: string;
  higher_is_better: string;
  group: string;
  page: number | null;
  chunk: string;
  best: boolean;
}

export interface ResultTable {
  name: string;
  caption: string;
  pages: number[];
  rows: ResultRow[];
}

export interface ResultsPayload {
  paper: string;
  /** Rows in the payload, before any filter. */
  count: number;
  tables: ResultTable[];
}

const text = (value: unknown): string =>
  typeof value === "string" ? value : typeof value === "number" ? String(value) : "";

function parseRow(raw: unknown): ResultRow | null {
  if (!raw || typeof raw !== "object") return null;
  const r = raw as Record<string, unknown>;
  const value = text(r.value);
  if (!value) return null;
  return {
    model: text(r.model),
    metric: text(r.metric),
    dataset: text(r.dataset),
    setting: text(r.setting),
    value,
    higher_is_better: text(r.higher_is_better),
    group: text(r.group),
    page: typeof r.page === "number" ? r.page : null,
    chunk: text(r.chunk),
    best: r.best === true,
  };
}

function parseTable(raw: unknown, index: number): ResultTable | null {
  if (!raw || typeof raw !== "object") return null;
  const t = raw as Record<string, unknown>;
  const rows = (Array.isArray(t.rows) ? t.rows : []).map(parseRow).filter((row): row is ResultRow => row !== null);
  return {
    name: text(t.name) || `Table ${index + 1}`,
    caption: text(t.caption),
    pages: (Array.isArray(t.pages) ? t.pages : []).filter((p): p is number => typeof p === "number"),
    rows,
  };
}

export function countRows(tables: ResultTable[]): number {
  return tables.reduce((sum, table) => sum + table.rows.length, 0);
}

/** The server's results payload, or null when it isn't one. Rows without a value are dropped. */
export function parseResults(data: unknown): ResultsPayload | null {
  if (!data || typeof data !== "object") return null;
  const d = data as Record<string, unknown>;
  if (!Array.isArray(d.tables)) return null;
  const tables = d.tables.map(parseTable).filter((t): t is ResultTable => t !== null);
  return { paper: text(d.paper), count: countRows(tables), tables };
}

/**
 * The tables left after the filter: every whitespace-separated word of `query` must appear in
 * the row's model, metric, dataset or setting (case-insensitive); `bestOnly` keeps the rows
 * marked best. Tables with no rows left are dropped. Inputs are not mutated.
 */
export function filterTables(tables: ResultTable[], query: string, bestOnly: boolean): ResultTable[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (words.length === 0 && !bestOnly) return tables;
  return tables
    .map((table) => ({
      ...table,
      rows: table.rows.filter((row) => {
        if (bestOnly && !row.best) return false;
        const haystack = `${row.model}\n${row.metric}\n${row.dataset}\n${row.setting}`.toLowerCase();
        return words.every((word) => haystack.includes(word));
      }),
    }))
    .filter((table) => table.rows.length > 0);
}

/**
 * A stable React key for a row. The server keeps one row per (table, model, metric, dataset,
 * setting), so inside a table this is unique; the chunk is added as a tie-breaker. The index is
 * not used, so filtering doesn't make rows reuse each other's state (an open citation popover).
 */
export function rowKey(row: ResultRow): string {
  return [row.model, row.metric, row.dataset, row.setting, row.chunk].join("|");
}

/** The better-direction arrow, unless the paper's own metric label already has one ("Arena ↑"). */
export function direction(higherIsBetter: string, metric: string): string {
  if (/[↑↓]/.test(metric)) return "";
  if (higherIsBetter === "yes") return "↑";
  if (higherIsBetter === "no") return "↓";
  return "";
}

export function directionLabel(higherIsBetter: string): string {
  if (higherIsBetter === "yes") return "higher is better";
  if (higherIsBetter === "no") return "lower is better";
  return "";
}

export const DOWNLOAD_FORMATS = [
  { format: "csv", label: "CSV", extension: "csv" },
  { format: "md", label: "Markdown", extension: "md" },
  { format: "latex", label: "LaTeX", extension: "tex" },
] as const;

export type DownloadFormat = (typeof DOWNLOAD_FORMATS)[number]["format"];

/** The saved-run route for one export; `downloadUrl` adds the run identity. */
export function downloadPath(format: DownloadFormat): string {
  return `/api/results-table?format=${format}&download=1`;
}

/**
 * Only a 404 means "this paper has no results table" (no graph for it). An unreachable
 * server (status 0) and every other status stay errors, with Retry.
 */
export function isMissingResults(error: unknown): boolean {
  return typeof error === "object" && error !== null && (error as { status?: unknown }).status === 404;
}
