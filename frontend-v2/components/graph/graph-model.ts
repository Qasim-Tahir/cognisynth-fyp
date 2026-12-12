// Types, entity colours and small helpers for the knowledge-graph view (GET /api/graph-data).
// Ported from frontend/components/cognisynth/graph-model.ts.
//
// This is the one module outside app/globals.css that holds hex colours: three.js builds its
// materials from real colour values, and CSS variables are not available there. The legend,
// the entity panel and the SPO table take their entity colours from here as well, so a type
// has one colour everywhere.

export interface GraphNode {
  id: string;
  type: string;
  aliases?: string[];
  mentions?: number;
  x?: number;
  y?: number;
  z?: number;
}

export interface GraphLink {
  source: string | GraphNode;
  target: string | GraphNode;
  relType?: string;
  /** How many Neo4j edges this triple stands for (SCORED_ON is stored per dataset / setting). */
  count?: number;
}

export interface GraphData {
  nodes: GraphNode[];
  links: GraphLink[];
}

// kg_v2.ENTITY_TYPES, in legend order.
export const ENTITY_TYPES = [
  { type: "MODEL", label: "Model", color: "#ff4d4d" },
  { type: "DATASET", label: "Dataset", color: "#00d2ff" },
  { type: "METRIC", label: "Metric", color: "#ff9f43" },
  { type: "TECHNIQUE", label: "Technique", color: "#2ecc71" },
  { type: "TASK", label: "Task", color: "#a29bfe" },
  { type: "ARCHITECTURE_COMPONENT", label: "Architecture", color: "#00cec9" },
] as const;

/** Colour of a type the legend does not know. */
export const UNKNOWN_TYPE_COLOR = "#888888";

/** Scene colours that are not entity types (three.js needs real values, see above). */
export const SCENE_COLORS = {
  // The ink scheme of app/globals.css (`.theme-ink`): the graph sits in a dark viewing well.
  background: "#10141b",
  accent: "#9cb1ff",
  halo: "#ffffff",
  nodeLabelBackground: "rgba(16, 20, 27, 0.78)",
  linkLabelBackground: "rgba(156, 177, 255, 0.92)",
  linkLabelText: "#10141b",
  link: "rgba(150, 165, 195, 0.45)",
  linkDimmed: "rgba(120, 132, 158, 0.22)",
} as const;

const TYPE_COLORS: Record<string, string> = Object.fromEntries(ENTITY_TYPES.map((t) => [t.type, t.color]));

export function typeColor(type?: string): string {
  return (type && TYPE_COLORS[type]) || UNKNOWN_TYPE_COLOR;
}

export function typeLabel(type?: string): string {
  return ENTITY_TYPES.find((t) => t.type === type)?.label || type || "Unknown";
}

/** `#rrggbb` + alpha (0..1) → `#rrggbbaa`, for tinted badge backgrounds. */
export function withAlpha(hex: string, alpha: number): string {
  const byte = Math.round(Math.min(Math.max(alpha, 0), 1) * 255);
  return `${hex}${byte.toString(16).padStart(2, "0")}`;
}

/** force-graph replaces link ends with node objects once the simulation starts. */
export function linkEnds(link: GraphLink): [string, string] {
  const src = typeof link.source === "string" ? link.source : link.source.id;
  const tgt = typeof link.target === "string" ? link.target : link.target.id;
  return [src, tgt];
}

/** Node id → ids of the nodes it shares a relation with (either direction). */
export function neighbourMap(data: GraphData): Map<string, Set<string>> {
  const map = new Map<string, Set<string>>();
  for (const n of data.nodes) map.set(n.id, new Set());
  for (const link of data.links) {
    const [src, tgt] = linkEnds(link);
    if (src === tgt) continue;
    map.get(src)?.add(tgt);
    map.get(tgt)?.add(src);
  }
  return map;
}

export function relLabel(rel?: string): string {
  return (rel || "RELATED_TO").replace(/_/g, " ").toLowerCase();
}
