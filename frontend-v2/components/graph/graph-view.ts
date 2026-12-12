// Pure helpers behind the graph view: neighbour-based sizes, the visible subset, search,
// focus sets and the relation lists of the entity panel. No React, no three.js, so each is
// unit-tested.

import { linkEnds, type GraphData, type GraphLink, type GraphNode } from "./graph-model";

/** Labels are drawn for this many of the best-connected entities when nothing is focused. */
export const ALWAYS_LABELLED = 12;
export const MAX_MATCHES = 50;
/** A focus set no node is in: dims the whole graph when a search matches nothing. */
export const NO_MATCH: ReadonlySet<string> = new Set(["\u0000"]);

export function nodeIndex(nodes: GraphNode[]): Map<string, GraphNode> {
  return new Map(nodes.map((n) => [n.id, n]));
}

export function linkedCount(neighbours: Map<string, Set<string>>, id: string): number {
  return neighbours.get(id)?.size ?? 0;
}

/** Sphere radius from the number of linked entities, capped so hubs do not swallow the view. */
export function nodeRadius(neighbourCount: number): number {
  return Math.min(3 + 1.6 * Math.sqrt(neighbourCount), 14);
}

export function unlinkedCount(nodes: GraphNode[], neighbours: Map<string, Set<string>>): number {
  let count = 0;
  for (const n of nodes) if (!linkedCount(neighbours, n.id)) count++;
  return count;
}

/**
 * The nodes the graph draws. Entities without relations float off on their own and shrink the
 * rest of the graph when it is fitted to the screen, so they are hidden until asked for. The
 * `links` array is always the same one: link objects keep their label sprites, and node meshes
 * depend only on the full graph, so toggling this rebuilds neither.
 */
export function visibleSubset(data: GraphData, neighbours: Map<string, Set<string>>, showUnlinked: boolean): GraphData {
  if (showUnlinked) return data;
  const nodes = data.nodes.filter((n) => linkedCount(neighbours, n.id) > 0);
  return nodes.length === data.nodes.length ? data : { nodes, links: data.links };
}

/** The best-connected entities, which keep their label so the overview stays readable. */
export function importantIds(neighbours: Map<string, Set<string>>, limit = ALWAYS_LABELLED): Set<string> {
  return new Set(
    [...neighbours.entries()]
      .filter(([, set]) => set.size > 0)
      .sort((a, b) => b[1].size - a[1].size)
      .slice(0, limit)
      .map(([id]) => id),
  );
}

/** Curvature per link, so parallel and reverse edges between the same two nodes do not overlap. */
export function curvatureMap(links: GraphLink[]): Map<GraphLink, number> {
  const byPair = new Map<string, GraphLink[]>();
  for (const link of links) {
    const key = linkEnds(link).sort().join("\u0000");
    const group = byPair.get(key);
    if (group) group.push(link);
    else byPair.set(key, [link]);
  }
  const out = new Map<GraphLink, number>();
  for (const group of byPair.values()) {
    group.forEach((link, i) => out.set(link, group.length > 1 ? 0.25 * (i + 1) : 0));
  }
  return out;
}

/** 0 exact, 1 prefix, 2 substring (over the id and aliases); -1 no match. `q` is lower case. */
export function matchRank(node: GraphNode, q: string): number {
  const names = [node.id, ...(node.aliases || [])].map((s) => s.toLowerCase());
  if (names.some((s) => s === q)) return 0;
  if (names.some((s) => s.startsWith(q))) return 1;
  if (names.some((s) => s.includes(q))) return 2;
  return -1;
}

/** Entities matching the search text, best match first, then best connected, then by name. */
export function searchMatches(
  nodes: GraphNode[],
  neighbours: Map<string, Set<string>>,
  query: string,
  limit = MAX_MATCHES,
): GraphNode[] {
  const q = query.trim().toLowerCase();
  if (!q) return [];
  return nodes
    .map((node) => ({ node, rank: matchRank(node, q) }))
    .filter((m) => m.rank >= 0)
    .sort(
      (a, b) =>
        a.rank - b.rank ||
        linkedCount(neighbours, b.node.id) - linkedCount(neighbours, a.node.id) ||
        a.node.id.localeCompare(b.node.id),
    )
    .slice(0, limit)
    .map((m) => m.node);
}

/** Entities to keep bright: search matches, else the selection and its neighbours; empty dims nothing. */
export function focusSet(
  query: string,
  matches: GraphNode[],
  selectedId: string | null,
  neighbours: Map<string, Set<string>>,
): Set<string> {
  if (query.trim()) return matches.length ? new Set(matches.map((n) => n.id)) : (NO_MATCH as Set<string>);
  if (selectedId) return new Set([selectedId, ...(neighbours.get(selectedId) || [])]);
  return new Set<string>();
}

export function countsByType(nodes: GraphNode[]): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const n of nodes) counts[n.type] = (counts[n.type] || 0) + 1;
  return counts;
}

export interface RelationGroup {
  dir: "out" | "in";
  rel: string;
  items: { id: string; count: number }[];
}

/** Relations of one entity from the loaded graph, grouped by direction and type (outgoing first). */
export function relationGroups(links: GraphLink[], selectedId: string | null): RelationGroup[] {
  if (!selectedId) return [];
  const groups = new Map<string, RelationGroup>();
  for (const link of links) {
    const [src, tgt] = linkEnds(link);
    if (src !== selectedId && tgt !== selectedId) continue;
    const dir = src === selectedId ? "out" : "in";
    const rel = link.relType || "RELATED_TO";
    const key = `${dir}|${rel}`;
    let group = groups.get(key);
    if (!group) groups.set(key, (group = { dir, rel, items: [] }));
    group.items.push({ id: dir === "out" ? tgt : src, count: link.count ?? 1 });
  }
  return [...groups.values()].sort((a, b) => (a.dir === b.dir ? a.rel.localeCompare(b.rel) : a.dir === "out" ? -1 : 1));
}

export function mostConnected(
  nodes: GraphNode[],
  neighbours: Map<string, Set<string>>,
  limit = 15,
): { node: GraphNode; count: number }[] {
  return nodes
    .map((node) => ({ node, count: linkedCount(neighbours, node.id) }))
    .filter((x) => x.count > 0)
    .sort((a, b) => b.count - a.count)
    .slice(0, limit);
}

/** Drops (and disposes) the entries whose key is not in `keep`. Returns how many were removed. */
export function pruneMissing<K, V>(map: Map<K, V>, keep: { has(key: K): boolean }, dispose: (value: V) => void): number {
  let removed = 0;
  for (const [key, value] of map) {
    if (keep.has(key)) continue;
    dispose(value);
    map.delete(key);
    removed++;
  }
  return removed;
}
