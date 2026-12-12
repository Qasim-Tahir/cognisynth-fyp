import { describe, expect, it } from "vitest";

import { ENTITY_TYPES, UNKNOWN_TYPE_COLOR, linkEnds, neighbourMap, relLabel, typeColor, typeLabel, withAlpha } from "./graph-model";

describe("entity types", () => {
  it("lists the six kg_v2 entity types with distinct colours", () => {
    expect(ENTITY_TYPES.map((t) => t.type)).toEqual(["MODEL", "DATASET", "METRIC", "TECHNIQUE", "TASK", "ARCHITECTURE_COMPONENT"]);
    expect(new Set(ENTITY_TYPES.map((t) => t.color)).size).toBe(6);
  });

  it("looks up colour and label for every legend type", () => {
    for (const t of ENTITY_TYPES) {
      expect(typeColor(t.type)).toBe(t.color);
      expect(typeLabel(t.type)).toBe(t.label);
    }
  });

  it("does not know the v1 types the old table coloured", () => {
    for (const v1 of ["METHOD", "PERSON", "ORGANIZATION"]) expect(typeColor(v1)).toBe(UNKNOWN_TYPE_COLOR);
  });

  it("falls back for missing and unknown types", () => {
    expect(typeColor(undefined)).toBe(UNKNOWN_TYPE_COLOR);
    expect(typeLabel("")).toBe("Unknown");
    expect(typeLabel(undefined)).toBe("Unknown");
    expect(typeLabel("OTHER")).toBe("OTHER");
  });

  it("adds an alpha byte to a hex colour", () => {
    expect(withAlpha("#ff4d4d", 1)).toBe("#ff4d4dff");
    expect(withAlpha("#ff4d4d", 0)).toBe("#ff4d4d00");
    expect(withAlpha("#ff4d4d", 0.5)).toBe("#ff4d4d80");
    expect(withAlpha("#ff4d4d", 7)).toBe("#ff4d4dff");
  });
});

describe("links", () => {
  it("reads link ends before and after force-graph swaps in node objects", () => {
    expect(linkEnds({ source: "a", target: "b" })).toEqual(["a", "b"]);
    expect(linkEnds({ source: { id: "a", type: "MODEL" }, target: { id: "b", type: "TASK" } })).toEqual(["a", "b"]);
  });

  it("builds a symmetric neighbour map, ignoring self links", () => {
    const map = neighbourMap({
      nodes: [
        { id: "a", type: "MODEL" },
        { id: "b", type: "TASK" },
        { id: "c", type: "TASK" },
        { id: "lonely", type: "METRIC" },
      ],
      links: [
        { source: "a", target: "b" },
        { source: "b", target: "a", relType: "X" },
        { source: "c", target: "c" },
        { source: "a", target: "ghost" },
      ],
    });
    expect([...(map.get("a") ?? [])].sort()).toEqual(["b", "ghost"]);
    expect([...(map.get("b") ?? [])]).toEqual(["a"]);
    expect(map.get("c")?.size).toBe(0);
    expect(map.get("lonely")?.size).toBe(0);
    expect(map.has("ghost")).toBe(false);
  });

  it("labels relation types in lower case", () => {
    expect(relLabel("SCORED_ON")).toBe("scored on");
    expect(relLabel(undefined)).toBe("related to");
  });
});
