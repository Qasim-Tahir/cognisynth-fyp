import { describe, expect, it } from "vitest";

import { ENTITY_TYPES, typeColor } from "./graph-model";
import { CSV_HEADER, ROWS_PER_PAGE, csvCell, filterSpo, paginate, spoCsv, spoRows } from "./spo";

const nodes = [
  { id: "Transformer", type: "MODEL" },
  { id: "BLEU", type: "METRIC" },
  { id: 'say "hi", ok', type: "TASK" },
];
const links = [
  { source: "Transformer", target: "BLEU", relType: "SCORED_ON", count: 22 },
  { source: "BLEU", target: 'say "hi", ok', relType: "USES" },
  { source: { id: "Transformer", type: "MODEL" }, target: "ghost" },
];

describe("spoRows", () => {
  const rows = spoRows(nodes, links);

  it("takes entity types from the nodes, in the legend's vocabulary", () => {
    expect(rows[0].subject.type).toBe("MODEL");
    expect(rows[0].object.type).toBe("METRIC");
    const legend: readonly string[] = ENTITY_TYPES.map((t) => t.type);
    for (const r of rows) {
      for (const end of [r.subject, r.object]) {
        if (end.type) expect(legend).toContain(end.type);
      }
    }
    // the badge colour is the legend's, never the v1 one
    expect(typeColor(rows[0].subject.type)).toBe(ENTITY_TYPES[0].color);
  });

  it("keeps the edge count, defaulting to 1, and the default relation", () => {
    expect(rows.map((r) => r.count)).toEqual([22, 1, 1]);
    expect(rows[2].predicate).toBe("RELATED_TO");
  });

  it("marks an unlisted entity with an empty type instead of failing", () => {
    expect(rows[2].object).toEqual({ id: "ghost", type: "" });
  });

  it("gives every row a distinct key", () => {
    expect(new Set(rows.map((r) => r.key)).size).toBe(rows.length);
  });

  it("handles a large graph in one pass", () => {
    const many = Array.from({ length: 3000 }, (_, i) => ({ id: `n${i}`, type: "MODEL" }));
    const manyLinks = many.slice(1).map((n, i) => ({ source: many[i].id, target: n.id, relType: "USES" }));
    const start = performance.now();
    expect(spoRows(many, manyLinks)).toHaveLength(2999);
    expect(performance.now() - start).toBeLessThan(500);
  });
});

describe("filterSpo", () => {
  const rows = spoRows(nodes, links);

  it("matches subject, object and relation, as stored or as shown", () => {
    expect(filterSpo(rows, "transformer")).toHaveLength(2);
    expect(filterSpo(rows, "scored on")).toHaveLength(1);
    expect(filterSpo(rows, "SCORED_ON")).toHaveLength(1);
    expect(filterSpo(rows, "ghost")).toHaveLength(1);
    expect(filterSpo(rows, "nothing")).toHaveLength(0);
  });

  it("returns everything for blank text", () => {
    expect(filterSpo(rows, "   ")).toBe(rows);
  });
});

describe("paginate", () => {
  const rows = spoRows(
    Array.from({ length: 120 }, (_, i) => ({ id: `n${i}`, type: "MODEL" })),
    Array.from({ length: 120 }, (_, i) => ({ source: `n${i}`, target: `n${(i + 1) % 120}` })),
  );

  it("slices pages of 50 and reports the range", () => {
    expect(ROWS_PER_PAGE).toBe(50);
    expect(paginate(rows, 1)).toMatchObject({ page: 1, totalPages: 3, from: 1, to: 50 });
    expect(paginate(rows, 3)).toMatchObject({ page: 3, from: 101, to: 120 });
    expect(paginate(rows, 3).rows).toHaveLength(20);
  });

  it("clamps an out-of-range page and handles no rows", () => {
    expect(paginate(rows, 99).page).toBe(3);
    expect(paginate(rows, 0).page).toBe(1);
    expect(paginate(rows, Number.NaN).page).toBe(1);
    expect(paginate([], 1)).toMatchObject({ page: 1, totalPages: 1, from: 0, to: 0, rows: [] });
  });
});

describe("csv", () => {
  it("doubles quotes and wraps every cell", () => {
    expect(csvCell('say "hi", ok')).toBe('"say ""hi"", ok"');
    expect(csvCell(22)).toBe('"22"');
  });

  it("defuses spreadsheet formulas", () => {
    for (const bad of ["=SUM(A1)", "+1", "-2+3", "@cmd", "\tx"]) expect(csvCell(bad)).toBe(`"'${bad}"`);
    expect(csvCell("plain")).toBe('"plain"');
  });

  it("writes a header and one line per row with the count", () => {
    const csv = spoCsv(spoRows(nodes, links)).split("\n");
    expect(csv[0]).toBe(CSV_HEADER.map((h) => `"${h}"`).join(","));
    expect(csv).toHaveLength(4);
    expect(csv[1]).toBe('"Transformer","MODEL","SCORED_ON","BLEU","METRIC","22"');
    expect(csv[2]).toBe('"BLEU","METRIC","USES","say ""hi"", ok","TASK","1"');
  });
});
