import { describe, expect, it } from "vitest";

import { ApiError } from "@/lib/api";

import {
  countRows,
  direction,
  directionLabel,
  downloadPath,
  filterTables,
  isMissingResults,
  parseResults,
  rowKey,
  type ResultRow,
  type ResultTable,
} from "./model";

const row = (over: Partial<ResultRow> = {}): ResultRow => ({
  model: "DeepSeek-OCR",
  metric: "edit distance",
  dataset: "OmniDocBench",
  setting: "Tokens=100",
  value: "0.25",
  higher_is_better: "no",
  group: "",
  page: 12,
  chunk: "chunk_7",
  best: false,
  ...over,
});

const tables: ResultTable[] = [
  {
    name: "Table 1",
    caption: "",
    pages: [3],
    rows: [row({ best: true }), row({ model: "GOT-OCR2.0", value: "0.35" })],
  },
  { name: "Table 2", caption: "", pages: [], rows: [row({ model: "MinerU", dataset: "Fox", metric: "precision" })] },
];

describe("filterTables", () => {
  it("returns the same tables for an empty filter", () => {
    expect(filterTables(tables, "", false)).toBe(tables);
    expect(filterTables(tables, "   ", false)).toBe(tables);
  });

  it("matches model, metric, dataset and setting, case-insensitively", () => {
    expect(countRows(filterTables(tables, "got", false))).toBe(1);
    expect(countRows(filterTables(tables, "PRECISION", false))).toBe(1);
    expect(countRows(filterTables(tables, "fox", false))).toBe(1);
    expect(countRows(filterTables(tables, "tokens=100", false))).toBe(3);
  });

  it("requires every word to match, in any order", () => {
    expect(countRows(filterTables(tables, "omnidocbench got", false))).toBe(1);
    expect(countRows(filterTables(tables, "fox got", false))).toBe(0);
  });

  it("keeps only best rows and drops emptied tables", () => {
    const result = filterTables(tables, "", true);
    expect(result).toHaveLength(1);
    expect(result[0].name).toBe("Table 1");
    expect(result[0].rows).toHaveLength(1);
  });

  it("combines the query and best-only, without mutating the input", () => {
    expect(filterTables(tables, "got", true)).toEqual([]);
    expect(tables[0].rows).toHaveLength(2);
  });
});

describe("parseResults", () => {
  it("rejects anything that is not a results payload", () => {
    expect(parseResults(null)).toBeNull();
    expect(parseResults("no")).toBeNull();
    expect(parseResults({ tables: "x" })).toBeNull();
  });

  it("reads tables and drops rows without a value", () => {
    const parsed = parseResults({
      paper: "P",
      count: 99,
      tables: [{ name: "T", caption: "c", pages: [1, "x"], rows: [{ model: "m", value: "1" }, { model: "n" }, 5] }],
    });
    expect(parsed?.paper).toBe("P");
    expect(parsed?.count).toBe(1);
    expect(parsed?.tables[0].pages).toEqual([1]);
    expect(parsed?.tables[0].rows[0]).toMatchObject({ model: "m", value: "1", best: false, page: null, chunk: "" });
  });

  it("accepts an empty result set", () => {
    expect(parseResults({ paper: "", count: 0, tables: [] })).toEqual({ paper: "", count: 0, tables: [] });
  });
});

describe("direction", () => {
  it("shows an arrow unless the metric already has one", () => {
    expect(direction("yes", "accuracy")).toBe("↑");
    expect(direction("no", "error")).toBe("↓");
    expect(direction("yes", "Arena ↑")).toBe("");
    expect(direction("", "x")).toBe("");
    expect(directionLabel("no")).toBe("lower is better");
    expect(directionLabel("")).toBe("");
  });
});

describe("rowKey", () => {
  it("is stable across filtering and differs between rows of a table", () => {
    const [first, second] = tables[0].rows;
    expect(rowKey(first)).not.toBe(rowKey(second));
    const filtered = filterTables(tables, "got", false);
    expect(rowKey(filtered[0].rows[0])).toBe(rowKey(second));
    expect(rowKey(first)).toBe("DeepSeek-OCR|edit distance|OmniDocBench|Tokens=100|chunk_7");
  });
});

describe("downloads and errors", () => {
  it("builds one route per format", () => {
    expect(downloadPath("latex")).toBe("/api/results-table?format=latex&download=1");
  });

  it("calls only a 404 'no results'", () => {
    expect(isMissingResults(new ApiError("none", 404))).toBe(true);
    expect(isMissingResults(new ApiError("down", 0))).toBe(false);
    expect(isMissingResults(new ApiError("boom", 409))).toBe(false);
    expect(isMissingResults(new Error("x"))).toBe(false);
    expect(isMissingResults(null)).toBe(false);
  });
});
