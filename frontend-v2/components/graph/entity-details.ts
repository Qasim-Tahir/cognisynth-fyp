// GET /api/entity/:name for one entity: its relations with the passages they came from.
// Parsed defensively (an older archive may lack a field), then grouped for the panel. Pure.

export interface EntityRelation {
  rel: string;
  dir: "out" | "in";
  other: string;
  other_type: string;
  value: string;
  dataset: string;
  setting: string;
  table: string;
  group: string;
  higher_is_better: string;
  pages: number[];
  source_chunks: string[];
}

export interface EntityDetails {
  name: string;
  type: string;
  aliases: string[];
  mentions: number;
  relations: EntityRelation[];
}

const text = (v: unknown): string => (typeof v === "string" ? v : "");
const list = <T>(v: unknown, keep: (x: unknown) => x is T): T[] => (Array.isArray(v) ? v.filter(keep) : []);
const isString = (x: unknown): x is string => typeof x === "string";
const isNumber = (x: unknown): x is number => typeof x === "number" && Number.isFinite(x);

/** Null when the answer is not an entity record at all. */
export function parseEntityDetails(raw: unknown): EntityDetails | null {
  if (!raw || typeof raw !== "object") return null;
  const r = raw as Record<string, unknown>;
  if (typeof r.name !== "string") return null;
  const relations = (Array.isArray(r.relations) ? r.relations : []).flatMap((item): EntityRelation[] => {
    if (!item || typeof item !== "object") return [];
    const x = item as Record<string, unknown>;
    if (typeof x.rel !== "string" || typeof x.other !== "string") return [];
    return [
      {
        rel: x.rel,
        dir: x.dir === "in" ? "in" : "out",
        other: x.other,
        other_type: text(x.other_type),
        // A missing value is "", never "undefined" in the table.
        value: typeof x.value === "number" ? String(x.value) : text(x.value),
        dataset: text(x.dataset),
        setting: text(x.setting),
        table: text(x.table),
        group: text(x.group),
        higher_is_better: text(x.higher_is_better),
        pages: list(x.pages, isNumber),
        source_chunks: list(x.source_chunks, isString),
      },
    ];
  });
  return {
    name: r.name,
    type: text(r.type),
    aliases: list(r.aliases, isString),
    mentions: isNumber(r.mentions) ? r.mentions : 0,
    relations,
  };
}

export const evidenceKey = (dir: string, rel: string, other: string): string => `${dir}|${rel}|${other}`;

/** Evidence rows per (direction, relation, other entity). */
export function evidenceByTriple(details: EntityDetails | null): Map<string, EntityRelation[]> {
  const map = new Map<string, EntityRelation[]>();
  for (const r of details?.relations ?? []) {
    const key = evidenceKey(r.dir, r.rel, r.other);
    const rows = map.get(key);
    if (rows) rows.push(r);
    else map.set(key, [r]);
  }
  return map;
}

export interface ScoreGroup {
  other: string;
  rows: EntityRelation[];
}

const scoreOrder = (r: EntityRelation) => `${r.table}|${r.dataset}|${r.setting}`;

/** SCORED_ON values grouped by the entity on the other end (the metric for a model, and so on). */
export function scoreGroups(details: EntityDetails | null): ScoreGroup[] {
  const groups = new Map<string, EntityRelation[]>();
  for (const r of details?.relations ?? []) {
    if (r.rel !== "SCORED_ON" || !r.value) continue;
    const rows = groups.get(r.other);
    if (rows) rows.push(r);
    else groups.set(r.other, [r]);
  }
  return [...groups.entries()].map(([other, rows]) => ({
    other,
    rows: [...rows].sort((a, b) => scoreOrder(a).localeCompare(scoreOrder(b), undefined, { numeric: true })),
  }));
}

export interface SourceChip {
  chunk: string;
  label: string;
}

/**
 * Up to `limit` distinct source passages. `pages` is not aligned with `source_chunks`, so a page
 * label is only certain when a relation cites a single chunk.
 */
export function sourceChips(rows: EntityRelation[], limit = 3): SourceChip[] {
  const seen = new Map<string, string>();
  for (const r of rows) {
    for (const chunk of r.source_chunks) {
      if (seen.has(chunk)) continue;
      seen.set(chunk, r.source_chunks.length === 1 && r.pages.length ? `p. ${r.pages[0]}` : `src ${seen.size + 1}`);
    }
  }
  return [...seen.entries()].slice(0, limit).map(([chunk, label]) => ({ chunk, label }));
}
