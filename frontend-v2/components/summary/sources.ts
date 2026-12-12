// The per-field source references behind the summary (GET /api/summary-sources): which
// chunks each of the 11 answers was written from. Parsing is defensive, because the shape
// comes from two routes (saved_runs.js `summarySources`, and server.js for the live paper).
// Response: { title, primary_model, fields: { <field key>: { sources: [...], graph_facts,
// row_repaired, repaired } } }, field keys lower-case: abstract, problem, approach, ...

import { CHUNK_ID } from "@/lib/chunks";

export interface FieldSource {
  chunk: string;
  section: string;
  page: number | null;
  type: string;
  /** "graph": a chunk a cited knowledge-graph fact was extracted from. */
  via?: "graph";
}

export interface FieldEvidence {
  sources: FieldSource[];
  graphFacts: number;
  /** A number was attached to the wrong table row; the answer was rewritten and re-checked. */
  rowRepaired: boolean;
}

/** Keyed by `normalizeFieldKey`, so a heading finds its entry whatever the key's spelling. */
export type SummarySources = Record<string, FieldEvidence>;

/** `Related Work`, `related_work` and `Related-work:` all become `related_work`. */
export function normalizeFieldKey(text: string): string {
  return text
    .normalize("NFKD")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "");
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);

function parseSource(raw: unknown): FieldSource | null {
  if (!isRecord(raw) || typeof raw.chunk !== "string" || !CHUNK_ID.test(raw.chunk)) return null;
  const page = typeof raw.page === "number" && Number.isFinite(raw.page) && raw.page > 0 ? raw.page : null;
  return {
    chunk: raw.chunk,
    section: typeof raw.section === "string" ? raw.section : "",
    page,
    type: typeof raw.type === "string" ? raw.type : "text",
    ...(raw.via === "graph" ? { via: "graph" as const } : {}),
  };
}

/** Reads the response; anything that doesn't look like a field entry is skipped, never thrown on. */
export function parseSummarySources(raw: unknown): SummarySources {
  const out: SummarySources = {};
  const fields = isRecord(raw) && isRecord(raw.fields) ? raw.fields : {};
  for (const [key, value] of Object.entries(fields)) {
    if (!isRecord(value)) continue;
    const seen = new Set<string>();
    const sources: FieldSource[] = [];
    for (const item of Array.isArray(value.sources) ? value.sources : []) {
      const source = parseSource(item);
      if (source && !seen.has(source.chunk)) {
        seen.add(source.chunk);
        sources.push(source);
      }
    }
    const graphFacts = typeof value.graph_facts === "number" && value.graph_facts > 0 ? Math.floor(value.graph_facts) : 0;
    out[normalizeFieldKey(key)] = { sources, graphFacts, rowRepaired: value.row_repaired === true };
  }
  return out;
}

/** The evidence for the field a level-3 heading names ("### Results"), or undefined. */
export function findFieldEvidence(sources: SummarySources | null, headingText: string): FieldEvidence | undefined {
  if (!sources) return undefined;
  const key = normalizeFieldKey(headingText);
  if (!key) return undefined;
  const evidence = Object.hasOwn(sources, key) ? sources[key] : undefined;
  return evidence && (evidence.sources.length > 0 || evidence.graphFacts > 0) ? evidence : undefined;
}

/** The chip text: the page, "fig." for a figure, else the chunk number. */
export function sourceLabel(source: FieldSource): string {
  if (source.page) return `p. ${source.page}`;
  if (source.type === "figure" || source.type === "picture") return "fig.";
  return source.chunk.replace("chunk_", "#");
}

export function sourceTitle(source: FieldSource): string {
  const where = [source.page ? `page ${source.page}` : "", source.section].filter(Boolean).join(", ");
  const base = source.via === "graph" ? `Source of a graph fact: ${source.chunk}` : `Source ${source.chunk}`;
  return where ? `${base} (${where})` : base;
}
