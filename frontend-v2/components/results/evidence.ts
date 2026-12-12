// Defensive parsing shared by saved chat cards and the run-bound comparison control.
export interface ResultEvidence {
  kind: "row" | "comparison" | "ablation";
  text: string;
  label: string;
  source_chunks: string[];
  model: string;
  metric: string;
  dataset: string;
  setting: string;
  value: string;
  conflicts: string[];
  display_warning: string;
}
export interface ResultRoute { route: string; rows_found: number; computed: number }
const record = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);
const text = (v: unknown): string => typeof v === "string" ? v : "";
const strings = (v: unknown): string[] => Array.isArray(v) ? v.filter((s): s is string => typeof s === "string") : [];
export function parseResultEvidence(value: unknown): ResultEvidence[] | undefined {
  if (!Array.isArray(value)) return undefined;
  return value.filter(record).flatMap(v => {
    if (!["row", "comparison", "ablation"].includes(text(v.kind)) || !text(v.text).trim()) return [];
    return [{ kind: v.kind as ResultEvidence["kind"], text: text(v.text), label: text(v.label),
      source_chunks: strings(v.source_chunks).filter(s => /^chunk_\d{1,6}$/.test(s)),
      model: text(v.model), metric: text(v.metric), dataset: text(v.dataset), setting: text(v.setting),
      value: text(v.value), display_warning: text(v.display_warning), conflicts: strings(v.conflicts) }];
  });
}
export function parseResultRoute(value: unknown): ResultRoute | undefined {
  if (!record(value) || !["default", "lookup", "comparison", "ablation"].includes(text(value.route))) return undefined;
  return { route: text(value.route), rows_found: typeof value.rows_found === "number" ? value.rows_found : 0,
    computed: typeof value.computed === "number" ? value.computed : 0 };
}
export interface InspectRow { id: number; model: string; metric: string; dataset: string; setting: string; value: string; source_chunks: string[]; conflicts: string[] }
export interface PairComparison { compatible: boolean; reason: string; absolute_text: string; absolute_unit: string; relative_text: string | null; effect: string; direction: string; changed_condition: string }
export interface Inspection { rows: InspectRow[]; comparison?: PairComparison }
export function parseInspection(raw: unknown): Inspection | null {
  if (!record(raw) || !Array.isArray(raw.rows)) return null;
  const rows = raw.rows.filter(record).flatMap(v => Number.isInteger(v.id) && typeof v.id === "number" && v.id >= 0 ? [{ id: v.id,
    model: text(v.model), metric: text(v.metric), dataset: text(v.dataset), setting: text(v.setting), value: text(v.value),
    source_chunks: strings(v.source_chunks).filter(s => /^chunk_\d{1,6}$/.test(s)), conflicts: strings(v.conflicts) }] : []);
  const c = raw.comparison;
  const comparison = record(c) && typeof c.compatible === "boolean" ? { compatible: c.compatible, reason: text(c.reason),
    absolute_text: text(c.absolute_text), absolute_unit: text(c.absolute_unit), relative_text: typeof c.relative_text === "string" ? c.relative_text : null,
    effect: text(c.effect), direction: text(c.direction), changed_condition: text(c.changed_condition) } : undefined;
  return { rows, ...(comparison ? { comparison } : {}) };
}
