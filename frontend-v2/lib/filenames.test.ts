import { describe, expect, it } from "vitest";

import { paperFilename, paperSlug, slugify } from "./filenames";

describe("slugify", () => {
  it("lowercases, strips accents and punctuation", () => {
    expect(slugify("DeepSeek-OCR: Contexts Optical Compression")).toBe("deepseek_ocr_contexts_optical_compression");
    expect(slugify("Über Café")).toBe("uber_cafe");
    expect(slugify("paper.v2.PDF")).toBe("paper_v2");
    expect(slugify("  ***  ")).toBe("");
  });

  it("caps the length without a trailing underscore", () => {
    const slug = slugify(`${"word ".repeat(30)}`);
    expect(slug.length).toBeLessThanOrEqual(60);
    expect(slug.endsWith("_")).toBe(false);
  });
});

describe("paperSlug", () => {
  it("uses the title, then the stem, then the file name", () => {
    expect(paperSlug({ title: "Attention Is All You Need", stem: "attention" })).toBe("attention_is_all_you_need");
    expect(paperSlug({ title: "", stem: "2510.05096v2" })).toBe("2510_05096v2");
    expect(paperSlug({ title: "!!!", original_filename: "deepseek.pdf" })).toBe("deepseek");
    expect(paperSlug(null)).toBe("paper");
  });

  it("never depends on the summary heading", () => {
    // The old UI named every export after the summary's H1, "Paper Summary".
    expect(paperFilename({ title: "DeepSeek-OCR" }, "summary", "pdf")).toBe("deepseek_ocr_summary.pdf");
  });
});

describe("paperFilename", () => {
  it("joins slug, what and extension", () => {
    expect(paperFilename({ title: "X" }, "results table", ".csv")).toBe("x_results_table.csv");
    expect(paperFilename({ title: "X" }, "", "md")).toBe("x_export.md");
  });
});
