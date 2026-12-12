import { describe, expect, it } from "vitest";

import { neighbourMap, type GraphData, type GraphLink, type GraphNode } from "./graph-model";
import {
  NO_MATCH,
  countsByType,
  curvatureMap,
  focusSet,
  importantIds,
  matchRank,
  mostConnected,
  nodeIndex,
  nodeRadius,
  pruneMissing,
  relationGroups,
  searchMatches,
  unlinkedCount,
  visibleSubset,
} from "./graph-view";

const node = (id: string, type = "MODEL", aliases: string[] = []): GraphNode => ({ id, type, aliases });
const data: GraphData = {
  nodes: [
    node("Transformer", "MODEL", ["the Transformer"]),
    node("BLEU", "METRIC"),
    node("WMT", "DATASET"),
    node("Adam", "TECHNIQUE"),
    node("orphan", "TASK"),
  ],
  links: [
    { source: "Transformer", target: "BLEU", relType: "SCORED_ON", count: 22 },
    { source: "Transformer", target: "WMT", relType: "EVALUATED_ON" },
    { source: "Transformer", target: "Adam", relType: "USES" },
    { source: "WMT", target: "Transformer", relType: "USED_BY" },
  ],
};
const neighbours = neighbourMap(data);

describe("visibleSubset", () => {
  it("hides entities without relations but keeps the same links array", () => {
    const shown = visibleSubset(data, neighbours, false);
    expect(shown.nodes.map((n) => n.id)).toEqual(["Transformer", "BLEU", "WMT", "Adam"]);
    expect(shown.links).toBe(data.links);
  });

  it("returns the data itself when asked for everything or nothing is unlinked", () => {
    expect(visibleSubset(data, neighbours, true)).toBe(data);
    const linked: GraphData = { nodes: data.nodes.slice(0, 4), links: data.links };
    expect(visibleSubset(linked, neighbourMap(linked), false)).toBe(linked);
  });

  it("counts the unlinked entities", () => {
    expect(unlinkedCount(data.nodes, neighbours)).toBe(1);
  });

  it("leaves node sizes alone: they come from the full graph's neighbours, not the shown subset", () => {
    const radii = (g: GraphData) => g.nodes.map((n) => nodeRadius(neighbours.get(n.id)?.size ?? 0));
    const hidden = visibleSubset(data, neighbours, false);
    const all = visibleSubset(data, neighbours, true);
    expect(radii(all).slice(0, hidden.nodes.length)).toEqual(radii(hidden));
  });
});

describe("nodeRadius", () => {
  it("grows with connections and is capped", () => {
    expect(nodeRadius(0)).toBe(3);
    expect(nodeRadius(4)).toBeCloseTo(6.2);
    expect(nodeRadius(10_000)).toBe(14);
  });
});

describe("importantIds / mostConnected", () => {
  it("ranks by neighbour count and skips unlinked entities", () => {
    expect([...importantIds(neighbours, 2)]).toEqual(["Transformer", "BLEU"]);
    expect(importantIds(neighbours, 99).has("orphan")).toBe(false);
    expect(mostConnected(data.nodes, neighbours, 1)).toEqual([{ node: data.nodes[0], count: 3 }]);
  });
});

describe("curvatureMap", () => {
  it("curves parallel and reverse links, and leaves single ones straight", () => {
    const curved = curvatureMap(data.links);
    expect(curved.get(data.links[0])).toBe(0);
    expect(curved.get(data.links[1])).toBe(0.25);
    expect(curved.get(data.links[3])).toBe(0.5);
    expect(curved.get(data.links[2])).toBe(0);
  });
});

describe("search", () => {
  it("ranks exact, then prefix, then substring, over ids and aliases", () => {
    const nodes = [node("attention"), node("self-attention"), node("multi-head attention", "TECHNIQUE", ["MHA"]), node("atten")];
    expect(matchRank(nodes[0], "attention")).toBe(0);
    expect(matchRank(nodes[1], "attention")).toBe(2);
    expect(matchRank(nodes[2], "mha")).toBe(0);
    expect(matchRank(nodes[0], "zzz")).toBe(-1);
    const found = searchMatches(nodes, new Map(), "Attention ");
    expect(found.map((n) => n.id)).toEqual(["attention", "multi-head attention", "self-attention"]);
  });

  it("breaks ties by connections, caps the list and ignores blank text", () => {
    const found = searchMatches(data.nodes, neighbours, "t", 1);
    expect(found.map((n) => n.id)).toEqual(["Transformer"]);
    expect(searchMatches(data.nodes, neighbours, "  ")).toEqual([]);
  });
});

describe("focusSet", () => {
  it("prefers search matches, then the selection and its neighbours, else dims nothing", () => {
    expect([...focusSet("blue", [data.nodes[1]], "Adam", neighbours)]).toEqual(["BLEU"]);
    expect(focusSet("zzz", [], null, neighbours)).toBe(NO_MATCH);
    expect([...focusSet("", [], "WMT", neighbours)].sort()).toEqual(["Transformer", "WMT"]);
    expect(focusSet("", [], null, neighbours).size).toBe(0);
  });
});

describe("countsByType / nodeIndex", () => {
  it("counts per type and indexes by id", () => {
    expect(countsByType(data.nodes)).toEqual({ MODEL: 1, METRIC: 1, DATASET: 1, TECHNIQUE: 1, TASK: 1 });
    expect(nodeIndex(data.nodes).get("BLEU")?.type).toBe("METRIC");
  });
});

describe("relationGroups", () => {
  it("groups by direction and type, outgoing first, with edge counts", () => {
    const groups = relationGroups(data.links, "Transformer");
    expect(groups.map((g) => `${g.dir}:${g.rel}`)).toEqual(["out:EVALUATED_ON", "out:SCORED_ON", "out:USES", "in:USED_BY"]);
    expect(groups[1].items).toEqual([{ id: "BLEU", count: 22 }]);
    expect(groups[3].items).toEqual([{ id: "WMT", count: 1 }]);
    expect(relationGroups(data.links, null)).toEqual([]);
  });

  it("reads links whose ends are already node objects", () => {
    const links: GraphLink[] = [{ source: node("a"), target: node("b"), relType: "USES" }];
    expect(relationGroups(links, "b")[0]).toMatchObject({ dir: "in", items: [{ id: "a" }] });
  });
});

describe("pruneMissing", () => {
  it("disposes and drops only the entries that are gone", () => {
    const disposed: string[] = [];
    const map = new Map([
      ["a", "A"],
      ["b", "B"],
      ["c", "C"],
    ]);
    const removed = pruneMissing(map, new Set(["b"]), (v) => disposed.push(v));
    expect(removed).toBe(2);
    expect(disposed).toEqual(["A", "C"]);
    expect([...map.keys()]).toEqual(["b"]);
  });
});
