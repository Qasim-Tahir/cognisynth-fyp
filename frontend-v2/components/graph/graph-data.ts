// GET /api/graph-data, checked before the 3-D engine sees it: force-graph throws on a link whose
// end is not a node and mishandles duplicate ids, so those are dropped and counted instead.

import type { GraphData, GraphLink, GraphNode } from "./graph-model";

export interface ParsedGraph {
  data: GraphData;
  /** Relations left out because an end is not a listed entity (or is the entity itself). */
  droppedLinks: number;
}

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);

/** Null when the answer is not a graph at all (no `nodes` / `links` arrays). */
export function parseGraph(raw: unknown): ParsedGraph | null {
  if (!isRecord(raw) || !Array.isArray(raw.nodes) || !Array.isArray(raw.links)) return null;

  const nodes: GraphNode[] = [];
  const ids = new Set<string>();
  for (const item of raw.nodes) {
    if (!isRecord(item) || typeof item.id !== "string" || !item.id || ids.has(item.id)) continue;
    ids.add(item.id);
    nodes.push({
      id: item.id,
      type: typeof item.type === "string" ? item.type : "",
      aliases: Array.isArray(item.aliases) ? item.aliases.filter((a): a is string => typeof a === "string") : [],
      mentions: typeof item.mentions === "number" && Number.isFinite(item.mentions) ? item.mentions : 0,
    });
  }

  const links: GraphLink[] = [];
  let droppedLinks = 0;
  for (const item of raw.links) {
    const ok =
      isRecord(item) && typeof item.source === "string" && typeof item.target === "string" && ids.has(item.source) && ids.has(item.target);
    if (!ok || item.source === item.target) {
      droppedLinks++;
      continue;
    }
    links.push({
      source: item.source as string,
      target: item.target as string,
      relType: typeof item.relType === "string" ? item.relType : undefined,
      count: typeof item.count === "number" && item.count > 0 ? item.count : 1,
    });
  }
  return { data: { nodes, links }, droppedLinks };
}
