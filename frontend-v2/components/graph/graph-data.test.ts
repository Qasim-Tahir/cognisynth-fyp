import { describe, expect, it } from "vitest";

import { parseGraph } from "./graph-data";

describe("parseGraph", () => {
  it("rejects answers that are not a graph", () => {
    expect(parseGraph(null)).toBeNull();
    expect(parseGraph({ nodes: [] })).toBeNull();
    expect(parseGraph({ error: "nope" })).toBeNull();
  });

  it("keeps a valid graph and defaults the optional fields", () => {
    const parsed = parseGraph({
      nodes: [{ id: "a", type: "MODEL", aliases: ["A", 3], mentions: 4 }, { id: "b" }],
      links: [{ source: "a", target: "b", relType: "USES", count: 3 }, { source: "b", target: "a" }],
    });
    expect(parsed?.droppedLinks).toBe(0);
    expect(parsed?.data.nodes[0]).toMatchObject({ aliases: ["A"], mentions: 4 });
    expect(parsed?.data.nodes[1]).toMatchObject({ type: "", aliases: [], mentions: 0 });
    expect(parsed?.data.links.map((l) => l.count)).toEqual([3, 1]);
  });

  it("drops duplicate ids, dangling links and self links, and counts them", () => {
    const parsed = parseGraph({
      nodes: [{ id: "a" }, { id: "a" }, { id: "" }, { id: 5 }, "x"],
      links: [{ source: "a", target: "ghost" }, { source: "a", target: "a" }, { source: 1, target: "a" }, null],
    });
    expect(parsed?.data.nodes).toHaveLength(1);
    expect(parsed?.data.links).toHaveLength(0);
    expect(parsed?.droppedLinks).toBe(4);
  });
});
