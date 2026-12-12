// The subject-predicate-object table behind the graph: rows, filter, pages and CSV.
// Pure. Entity types and colours come from graph-model.ts (the legend's), not from a table
// of their own: the old table coloured the v1 types METHOD / PERSON / ORGANIZATION.

import { linkEnds, relLabel, type GraphLink, type GraphNode } from "./graph-model";

export interface SpoEnd {
  id: string;
  /** Empty when the relation points at an entity the graph does not list. */
  type: string;
}

export interface SpoRow {
  key: string;
  subject: SpoEnd;
  /** Relation type as stored (`SCORED_ON`). */
  predicate: string;
  object: SpoEnd;
  /** How many stored edges this triple stands for. */
  count: number;
}

export const ROWS_PER_PAGE = 50;

/** One row per link. A `Map` makes the node lookups O(1) instead of a scan per link. */
export function spoRows(nodes: GraphNode[], links: GraphLink[]): SpoRow[] {
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const end = (id: string): SpoEnd => ({ id, type: byId.get(id)?.type ?? "" });
  return links.map((link, i) => {
    const [src, tgt] = linkEnds(link);
    const predicate = link.relType || "RELATED_TO";
    return { key: `${i}|${src}|${predicate}|${tgt}`, subject: end(src), predicate, object: end(tgt), count: link.count ?? 1 };
  });
}

/** Rows whose subject, relation (as stored or as shown) or object contains the text. */
export function filterSpo(rows: SpoRow[], term: string): SpoRow[] {
  const q = term.trim().toLowerCase();
  if (!q) return rows;
  return rows.filter(
    (r) =>
      r.subject.id.toLowerCase().includes(q) ||
      r.object.id.toLowerCase().includes(q) ||
      r.predicate.toLowerCase().includes(q) ||
      relLabel(r.predicate).includes(q),
  );
}

export interface SpoPage {
  rows: SpoRow[];
  /** The page actually shown, clamped to 1..totalPages. */
  page: number;
  totalPages: number;
  /** 1-based first and last row shown; 0 / 0 when empty. */
  from: number;
  to: number;
}

export function paginate(rows: SpoRow[], page: number, size = ROWS_PER_PAGE): SpoPage {
  const totalPages = Math.max(1, Math.ceil(rows.length / size));
  const current = Math.min(Math.max(1, Math.trunc(page) || 1), totalPages);
  const start = (current - 1) * size;
  const slice = rows.slice(start, start + size);
  return { rows: slice, page: current, totalPages, from: slice.length ? start + 1 : 0, to: start + slice.length };
}

/**
 * One CSV cell. Quotes are doubled, and a cell that starts with = + - @ (or a tab / CR) gets a
 * leading apostrophe: entity names are model output, and a spreadsheet would run them as formulas.
 */
export function csvCell(value: string | number): string {
  let text = String(value);
  if (/^[=+\-@\t\r]/.test(text)) text = `'${text}`;
  return `"${text.replace(/"/g, '""')}"`;
}

export const CSV_HEADER = ["Subject", "Subject type", "Predicate", "Object", "Object type", "Count"];

/** The whole (filtered) list, not just the visible page. */
export function spoCsv(rows: SpoRow[]): string {
  const lines = rows.map((r) =>
    [r.subject.id, r.subject.type, r.predicate, r.object.id, r.object.type, r.count].map(csvCell).join(","),
  );
  return [CSV_HEADER.map(csvCell).join(","), ...lines].join("\n");
}
