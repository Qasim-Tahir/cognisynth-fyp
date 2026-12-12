import { describe, expect, it } from "vitest";

import type { SavedPaper } from "@/lib/api";
import { filterPapers, formatDate, paperName } from "./paper-list";

const paper = (over: Partial<SavedPaper>): SavedPaper => ({
  run_id: "aaaaaaaa-1111",
  paper_sha256: "sha",
  status: "complete",
  title: "Attention Is All You Need",
  original_filename: "attention.pdf",
  ...over,
});

describe("paperName", () => {
  it("prefers the title, then the file name, then the run id", () => {
    expect(paperName(paper({}))).toBe("Attention Is All You Need");
    expect(paperName(paper({ title: " " }))).toBe("attention.pdf");
    expect(paperName(paper({ title: "", original_filename: null }))).toBe("aaaaaaaa-1111");
  });
});

describe("filterPapers", () => {
  const papers = [paper({}), paper({ run_id: "bbbbbbbb-2222", title: "DeepSeek-OCR", original_filename: "deepseek.pdf" })];

  it("returns everything for an empty query", () => {
    expect(filterPapers(papers, "  ")).toHaveLength(2);
  });

  it("matches every word in the title, file name or run id, ignoring case", () => {
    expect(filterPapers(papers, "attention need")).toEqual([papers[0]]);
    expect(filterPapers(papers, "DEEPSEEK.pdf")).toEqual([papers[1]]);
    expect(filterPapers(papers, "bbbbbbbb")).toEqual([papers[1]]);
    expect(filterPapers(papers, "attention deepseek")).toEqual([]);
  });
});

describe("formatDate", () => {
  it("formats an ISO timestamp in UTC", () => {
    expect(formatDate("2026-10-14T19:52:44.789462+00:00")).toBe("14 Oct 2026");
  });

  it("returns an empty string for a missing or invalid value", () => {
    expect(formatDate(undefined)).toBe("");
    expect(formatDate("not a date")).toBe("");
  });
});
