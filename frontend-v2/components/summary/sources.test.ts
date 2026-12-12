import { describe, expect, it } from "vitest";

import { findFieldEvidence, normalizeFieldKey, parseSummarySources, sourceLabel, sourceTitle } from "./sources";

const RESPONSE = {
  title: "Paper",
  primary_model: "m",
  fields: {
    abstract: {
      sources: [
        { eid: "E1", chunk: "chunk_00001", section: "Abstract", page: 1, type: "text" },
        { eid: "E2", chunk: "chunk_00001", section: "Abstract", page: 1, type: "text" },
        { eid: "G1", chunk: "chunk_00007", section: "", page: null, type: "figure", via: "graph" },
        { chunk: "../etc/passwd", page: 1 },
        "nope",
      ],
      graph_facts: 2,
      row_repaired: true,
      repaired: false,
    },
    related_work: { sources: [], graph_facts: 0 },
    results: { sources: [{ chunk: "chunk_00044", page: 11, type: "table", section: "4. Evaluation" }], graph_facts: 0 },
    broken: "x",
  },
};

describe("normalizeFieldKey", () => {
  it("folds case, spaces, underscores and punctuation", () => {
    expect(normalizeFieldKey("Related Work")).toBe("related_work");
    expect(normalizeFieldKey("related_work")).toBe("related_work");
    expect(normalizeFieldKey(" Results: ")).toBe("results");
    expect(normalizeFieldKey("***")).toBe("");
  });
});

describe("parseSummarySources", () => {
  const parsed = parseSummarySources(RESPONSE);

  it("keeps valid chunks once, in order, and drops invalid ones", () => {
    expect(parsed.abstract.sources.map((s) => s.chunk)).toEqual(["chunk_00001", "chunk_00007"]);
    expect(parsed.abstract.sources[1]).toMatchObject({ via: "graph", type: "figure", page: null });
  });

  it("reads graph facts and the row-repaired flag", () => {
    expect(parsed.abstract.graphFacts).toBe(2);
    expect(parsed.abstract.rowRepaired).toBe(true);
    expect(parsed.results.rowRepaired).toBe(false);
  });

  it("skips entries that are not objects, and survives any input", () => {
    expect("broken" in parsed).toBe(false);
    for (const bad of [null, undefined, 3, "x", [], { fields: [] }, { fields: { a: null } }]) {
      expect(parseSummarySources(bad)).toEqual({});
    }
  });
});

describe("findFieldEvidence", () => {
  const parsed = parseSummarySources(RESPONSE);

  it("matches a heading by its normalised text", () => {
    expect(findFieldEvidence(parsed, "Abstract")?.sources).toHaveLength(2);
    expect(findFieldEvidence(parsed, "  RESULTS ")?.sources).toHaveLength(1);
  });

  it("returns nothing for unknown headings, empty fields and a missing response", () => {
    expect(findFieldEvidence(parsed, "At a Glance")).toBeUndefined();
    expect(findFieldEvidence(parsed, "Related Work")).toBeUndefined();
    expect(findFieldEvidence(null, "Abstract")).toBeUndefined();
    expect(findFieldEvidence(parsed, "")).toBeUndefined();
  });

  it("does not match inherited object properties", () => {
    expect(findFieldEvidence(parsed, "constructor")).toBeUndefined();
    expect(findFieldEvidence(parsed, "__proto__")).toBeUndefined();
  });
});

describe("sourceLabel / sourceTitle", () => {
  it("prefers the page, then figure, then the chunk number", () => {
    expect(sourceLabel({ chunk: "chunk_00044", page: 11, section: "", type: "table" })).toBe("p. 11");
    expect(sourceLabel({ chunk: "chunk_00007", page: null, section: "", type: "figure" })).toBe("fig.");
    expect(sourceLabel({ chunk: "chunk_00007", page: null, section: "", type: "text" })).toBe("#00007");
  });

  it("names the chunk, page and section, and marks graph sources", () => {
    expect(sourceTitle({ chunk: "chunk_00044", page: 11, section: "4. Evaluation", type: "table" })).toBe(
      "Source chunk_00044 (page 11, 4. Evaluation)",
    );
    expect(sourceTitle({ chunk: "chunk_00007", page: null, section: "", type: "text", via: "graph" })).toBe(
      "Source of a graph fact: chunk_00007",
    );
  });
});
