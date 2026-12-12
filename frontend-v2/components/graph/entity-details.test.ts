import { describe, expect, it } from "vitest";

import { evidenceByTriple, evidenceKey, parseEntityDetails, scoreGroups, sourceChips } from "./entity-details";

const relation = (over: Record<string, unknown> = {}) => ({
  rel: "USES",
  dir: "out",
  other: "attention",
  other_type: "TECHNIQUE",
  value: "",
  dataset: "",
  setting: "",
  table: "",
  group: "",
  higher_is_better: "unknown",
  pages: [2],
  source_chunks: ["chunk_00004"],
  ...over,
});

describe("parseEntityDetails", () => {
  it("rejects what is not an entity record", () => {
    expect(parseEntityDetails(null)).toBeNull();
    expect(parseEntityDetails("x")).toBeNull();
    expect(parseEntityDetails({ type: "MODEL" })).toBeNull();
  });

  it("fills missing fields instead of throwing, and drops malformed relations", () => {
    const d = parseEntityDetails({ name: "T", relations: [{ rel: "USES", other: "a" }, { rel: 3 }, null, { other: "x" }] });
    expect(d).toMatchObject({ name: "T", type: "", aliases: [], mentions: 0 });
    expect(d?.relations).toHaveLength(1);
    expect(d?.relations[0]).toMatchObject({ dir: "out", value: "", pages: [], source_chunks: [] });
  });

  it("turns a numeric value into text", () => {
    const d = parseEntityDetails({ name: "T", relations: [relation({ rel: "SCORED_ON", value: 28.4 })] });
    expect(d?.relations[0].value).toBe("28.4");
  });
});

describe("evidence and scores", () => {
  const details = parseEntityDetails({
    name: "T",
    relations: [
      relation(),
      relation({ other: "attention", source_chunks: ["chunk_00009"] }),
      relation({ rel: "SCORED_ON", other: "BLEU", other_type: "METRIC", value: "28.4", dataset: "WMT en-de", table: "Table 2" }),
      relation({ rel: "SCORED_ON", other: "BLEU", other_type: "METRIC", value: "41.8", dataset: "WMT en-fr", table: "Table 2" }),
      relation({ rel: "SCORED_ON", other: "F1", value: "" }),
    ],
  });

  it("collects the evidence rows of one triple", () => {
    expect(evidenceByTriple(details).get(evidenceKey("out", "USES", "attention"))).toHaveLength(2);
    expect(evidenceByTriple(null).size).toBe(0);
  });

  it("groups SCORED_ON values by the other entity and skips empty values", () => {
    const groups = scoreGroups(details);
    expect(groups.map((g) => g.other)).toEqual(["BLEU"]);
    expect(groups[0].rows.map((r) => r.value)).toEqual(["28.4", "41.8"]);
  });
});

describe("sourceChips", () => {
  it("labels with the page only when a relation cites one chunk", () => {
    const one = parseEntityDetails({ name: "T", relations: [relation({ pages: [7], source_chunks: ["chunk_00001"] })] })!.relations[0];
    const two = parseEntityDetails({ name: "T", relations: [relation({ pages: [7, 8], source_chunks: ["chunk_00002", "chunk_00003"] })] })!.relations[0];
    expect(sourceChips([one])).toEqual([{ chunk: "chunk_00001", label: "p. 7" }]);
    expect(sourceChips([two]).map((c) => c.label)).toEqual(["src 1", "src 2"]);
  });

  it("de-duplicates chunks and honours the limit", () => {
    const rows = parseEntityDetails({
      name: "T",
      relations: [relation({ source_chunks: ["chunk_1", "chunk_2"] }), relation({ source_chunks: ["chunk_2", "chunk_3"] })],
    })!.relations;
    expect(sourceChips(rows, 5).map((c) => c.chunk)).toEqual(["chunk_1", "chunk_2", "chunk_3"]);
    expect(sourceChips(rows, 2)).toHaveLength(2);
  });
});
