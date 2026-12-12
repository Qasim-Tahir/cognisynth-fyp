import { describe, expect, it } from "vitest";

import { inlineRuns, pdfSafeText, summaryToPdfBlocks, type PdfBlock, type PdfRun } from "./pdf-blocks";

const text = (runs: PdfRun[]) => runs.map((r) => r.text).join("");
const summarize = (blocks: PdfBlock[]) =>
  blocks.map((b) => {
    switch (b.type) {
      case "heading":
        return `h${b.level}:${text(b.runs)}`;
      case "paragraph":
        return `p:${text(b.runs)}`;
      case "list-item":
        return `li${b.depth}:${b.marker} ${text(b.runs)}`;
      case "quote":
        return `q:${text(b.runs)}`;
      case "code":
        return `code:${b.text}`;
      case "table":
        return `table:${[b.header, ...b.rows].map((row) => row.map(text).join("|")).join("/")}`;
      case "rule":
        return "rule";
    }
  });

describe("pdfSafeText", () => {
  it("turns the unverified mark into the word, without the warning sign", () => {
    expect(pdfSafeText("It scores 0.5⚠[unverified] here")).toBe("It scores 0.5 [unverified] here");
    expect(pdfSafeText("a ⚠[unverified]")).toBe("a [unverified]");
    expect(pdfSafeText("stray ⚠ sign")).toBe("stray sign");
  });

  it("maps characters Helvetica lacks, keeps Latin-1 and WinAnsi punctuation", () => {
    expect(pdfSafeText("high‑compression ≈ 10× − 2 ≤ 3 → α")).toBe("high-compression ~ 10× - 2 <= 3 -> alpha");
    expect(pdfSafeText("café “quoted” — 5 µs • …")).toBe("café “quoted” — 5 µs • …");
    expect(pdfSafeText("a b c​d")).toBe("a b cd");
  });

  it("never leaves a character the font can't draw", () => {
    expect(pdfSafeText("日本語 ok")).toBe("??? ok");
    expect(pdfSafeText("line\nbreak")).toBe("line\nbreak");
  });
});

describe("pdfSafeText: scripts and the real Attention summary lines", () => {
  it("writes super- and subscripts as plain text", () => {
    expect(pdfSafeText("10¹⁹ FLOPs")).toBe("10^19 FLOPs");
    expect(pdfSafeText("d_model⁻⁰·⁵")).toBe("d_model^-0.5");
    expect(pdfSafeText("β₁ = 0.9, β₂ = 0.98, ε = 10⁻⁹")).toBe(
      "beta1 = 0.9, beta2 = 0.98, epsilon = 10^-9",
    );
    expect(pdfSafeText("m² and xₙ₊₁ and aⁿ")).toBe("m^2 and xn+1 and a^n");
  });

  it("leaves no '?' for the characters the Attention summary uses", () => {
    const lines = [
      "Adam optimizer with β₁ = 0.9, β₂ = 0.98, ε = 10⁻⁹ and lrate = d_model⁻⁰·⁵ · min(step⁻⁰·⁵, step·warmup_steps⁻¹·⁵)",
      "a training cost of 2.3 × 10¹⁹ FLOPs; ≈ 12 hours; − 1; wait… multi‑head",
    ];
    const out = lines.map(pdfSafeText);
    for (const line of out) expect(line).not.toContain("?");
    expect(out[0]).toBe(
      "Adam optimizer with beta1 = 0.9, beta2 = 0.98, epsilon = 10^-9 and lrate = d_model^-0.5 · min(step^-0.5, step·warmup_steps^-1.5)",
    );
    expect(out[1]).toBe("a training cost of 2.3 × 10^19 FLOPs; ~ 12 hours; - 1; wait… multi-head");
  });
});

describe("inlineRuns: nesting, underscores, entities", () => {
  it("reads nested and combined emphasis", () => {
    expect(inlineRuns("**bold *it* more**")).toEqual([
      { text: "bold ", bold: true },
      { text: "it", bold: true, italic: true },
      { text: " more", bold: true },
    ]);
    expect(inlineRuns("a ***both*** b")).toEqual([{ text: "a " }, { text: "both", bold: true, italic: true }, { text: " b" }]);
    expect(inlineRuns("*it **bold** it*")).toEqual([
      { text: "it ", italic: true },
      { text: "bold", bold: true, italic: true },
      { text: " it", italic: true },
    ]);
  });

  it("reads _italic_ and __bold__ but not underscores inside words", () => {
    expect(inlineRuns("an _italic_ and __bold__ word")).toEqual([
      { text: "an " },
      { text: "italic", italic: true },
      { text: " and " },
      { text: "bold", bold: true },
      { text: " word" },
    ]);
    expect(inlineRuns("d_model = d_k and snake_case_name, warmup_steps")).toEqual([
      { text: "d_model = d_k and snake_case_name, warmup_steps" },
    ]);
  });

  it("decodes the entities the page decodes, once, but not inside code", () => {
    expect(text(inlineRuns("R&amp;D &lt;eos&gt; &quot;q&quot; it&#39;s &#x41; &amp;lt; &unknown;"))).toBe(
      "R&D <eos> \"q\" it's A &lt; &unknown;",
    );
    expect(inlineRuns("`a &amp; b`")).toEqual([{ text: "a &amp; b", code: true }]);
  });

  it("keeps emphasis markers that have no partner", () => {
    expect(text(inlineRuns("2 * 3 = 6 and **open"))).toBe("2 * 3 = 6 and **open");
  });
});

describe("inlineRuns", () => {
  it("splits bold, italic and code, merging neighbours with the same style", () => {
    expect(inlineRuns("a **b** c *d* `e` f")).toEqual([
      { text: "a " },
      { text: "b", bold: true },
      { text: " c " },
      { text: "d", italic: true },
      { text: " " },
      { text: "e", code: true },
      { text: " f" },
    ]);
  });

  it("keeps link text, never the url, and image alt text in brackets", () => {
    expect(text(inlineRuns("see [the paper](https://x.org/a_(b)) and ![fig](http://x/y.png)"))).toBe(
      "see the paper and [fig]",
    );
  });

  it("keeps lone asterisks and escapes", () => {
    expect(text(inlineRuns("3 * 4 * 5 and \\*literal\\*"))).toBe("3 * 4 * 5 and *literal*");
  });
});

describe("summaryToPdfBlocks", () => {
  it("keeps the order of the page: headings, hard-broken paragraphs, a rule, fields", () => {
    const md = [
      "# Paper Summary",
      "",
      "## At a Glance",
      "",
      "**Core Claim:** A.  ",
      "**Key Method:** B.",
      "",
      "---",
      "",
      "## Field-by-Field Breakdown",
      "",
      "### Abstract",
      "One long",
      "paragraph.",
    ].join("\n");
    const blocks = summaryToPdfBlocks(md);
    expect(summarize(blocks)).toEqual([
      "h1:Paper Summary",
      "h2:At a Glance",
      "p:Core Claim: A.\nKey Method: B.",
      "rule",
      "h2:Field-by-Field Breakdown",
      "h3:Abstract",
      "p:One long paragraph.",
    ]);
    const claim = blocks[2];
    expect(claim.type === "paragraph" && claim.runs[0]).toEqual({ text: "Core Claim:", bold: true });
  });

  it("keeps ordered-list numbers, counts up across a blank line, starts a new list after bullets, and nests by indent", () => {
    const md = ["3. three", "4. four", "   - nested", "5. five", "", "1. again", "1. counts up", "", "- a", "- b"].join("\n");
    expect(summarize(summaryToPdfBlocks(md))).toEqual([
      "li0:3. three",
      "li0:4. four",
      "li1:• nested",
      "li0:5. five",
      "li0:6. again",
      "li0:7. counts up",
      "li0:• a",
      "li0:• b",
    ]);
  });

  it("a blank line between items keeps one list: numbers count up and nesting stays", () => {
    expect(summarize(summaryToPdfBlocks("1. a\n\n1. b\n\n1. c"))).toEqual(["li0:1. a", "li0:2. b", "li0:3. c"]);
    const loose = ["- top", "", "  - child one", "", "  - child two", "", "- next", "", "1. numbered after bullets"].join("\n");
    expect(summarize(summaryToPdfBlocks(loose))).toEqual([
      "li0:• top",
      "li1:• child one",
      "li1:• child two",
      "li0:• next",
      "li0:1. numbered after bullets",
    ]);
  });

  it("an indented paragraph after a blank line stays in its item; an unindented one ends the list", () => {
    const md = ["1. first", "", "   still the first item", "", "2. second", "", "Outside paragraph.", "", "1. restarts"].join("\n");
    expect(summarize(summaryToPdfBlocks(md))).toEqual([
      "li0:1. first\n\nstill the first item",
      "li0:2. second",
      "p:Outside paragraph.",
      "li0:1. restarts",
    ]);
  });

  it("joins a list item's continuation lines", () => {
    expect(summarize(summaryToPdfBlocks("- first line\n  second line\n- next"))).toEqual([
      "li0:• first line second line",
      "li0:• next",
    ]);
  });

  it("renders the unverified mark as text and strips evidence markers", () => {
    const blocks = summaryToPdfBlocks("Beats it by 3 points ⚠[unverified] [E2] (see Table 2).");
    expect(summarize(blocks)).toEqual(["p:Beats it by 3 points [unverified] (see Table 2)."]);
  });

  it("reads tables, quotes, fenced code, display math and setext headings", () => {
    const md = [
      "| Model | Score |",
      "| --- | ---: |",
      "| A | 1 |",
      "| B | 2 |",
      "",
      "> quoted",
      "> text",
      "",
      "```",
      "code line",
      "```",
      "",
      "$$",
      "x = y",
      "$$",
      "",
      "Setext title",
      "------------",
      "",
      "$$a+b$$",
    ].join("\n");
    expect(summarize(summaryToPdfBlocks(md))).toEqual([
      "table:Model|Score/A|1/B|2",
      "q:quoted text",
      "code:code line",
      "code:x = y",
      "h2:Setext title",
      "code:a+b",
    ]);
  });

  it("pads and truncates table rows to the header width", () => {
    const md = ["| A | B | C |", "| - | - | - |", "| 1 |", "| 1 | 2 | 3 | 4 |"].join("\n");
    expect(summarize(summaryToPdfBlocks(md))).toEqual(["table:A|B|C/1||/1|2|3"]);
  });

  it("limits headings to four levels and tolerates empty input", () => {
    expect(summarize(summaryToPdfBlocks("###### deep"))).toEqual(["h4:deep"]);
    expect(summaryToPdfBlocks("")).toEqual([]);
    expect(summaryToPdfBlocks("\n\n  \n")).toEqual([]);
  });

  it("does not drop an unclosed fence's content", () => {
    expect(summarize(summaryToPdfBlocks("```\nopen"))).toEqual(["code:open"]);
  });
});
