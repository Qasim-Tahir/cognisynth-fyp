import { describe, expect, it } from "vitest";

import {
  CITE_HREF,
  FIGURE_LANG,
  UNVERIFIED_HREF,
  classifyHref,
  collapseBlankLines,
  collapseMathDelimiters,
  escapeHtmlLike,
  figureBlocks,
  figureLabel,
  linkifyCitations,
  markUnverified,
  normalizeNewlines,
  parseFigureToken,
  prepareMarkdown,
  promoteSectionHeadings,
  slugify,
  stripEvidenceMarkers,
} from "./markdown-prep";

const figures = (text: string) =>
  [...text.matchAll(new RegExp(`~~~~${FIGURE_LANG}\\n(.*)\\n~~~~`, "g"))].map((m) => parseFigureToken(m[1]));

describe("normalizeNewlines", () => {
  it("turns CRLF and CR into LF", () => {
    expect(normalizeNewlines("a\r\nb\rc\n")).toBe("a\nb\nc\n");
  });
});

describe("collapseMathDelimiters", () => {
  it("collapses the doubled delimiters in the old enriched_output.md", () => {
    // enriched_output.md (v1 era) lines 143 and 157, same shapes.
    expect(collapseMathDelimiters("$$$$N_{valid} = \\lceil x \\rceil$$$$")).toBe("\n$$\nN_{valid} = \\lceil x \\rceil\n$$\n");
    expect(collapseMathDelimiters("$$$f: A \\to B$$$")).toBe("\n$$\nf: A \\to B\n$$\n");
  });

  it("leaves ordinary display and inline math alone", () => {
    const text = "$$\nx = 1\n$$\n\nand $y$ inline";
    expect(collapseMathDelimiters(text)).toBe(text);
  });

  it("puts a one-line $$…$$ on its own lines and never touches dollar amounts in prose", () => {
    expect(collapseMathDelimiters("$$ a = b $$")).toBe("\n$$\na = b\n$$\n");
    const prose = "Generation cost is $0.001 per video, far cheaper than $$$5 or $$$10 alternatives.";
    expect(collapseMathDelimiters(prose)).toBe(prose);
  });
});

describe("promoteSectionHeadings", () => {
  it("promotes numbered and bare section lines (the old regex literal never matched)", () => {
    // The old code wrote /...${KNOWN_SECTIONS}.../ as a regex literal: "1 Introduction" came back unchanged.
    expect(promoteSectionHeadings("text\n\n1 Introduction\n\nmore")).toBe("text\n\n## 1 Introduction\n\nmore");
    expect(promoteSectionHeadings("\n2.3 Related Work\n")).toBe("\n## 2.3 Related Work\n");
    expect(promoteSectionHeadings("\nConclusion\n")).toBe("\n## Conclusion\n");
    expect(promoteSectionHeadings("\n4 Results\n")).toBe("\n## 4 Results\n");
    expect(promoteSectionHeadings("\nA Appendix\n")).toBe("\n## A Appendix\n");
  });

  it("leaves list items, sentences, existing headings and fenced content alone", () => {
    const untouched = [
      "\n1. Introduction\n", // an ordered list item
      "\nResults are shown in Table 2.\n", // a one-line paragraph
      "\nResults of the ablation on three benchmark datasets\n", // too long for a bare title
      "\n## 1. Introduction\n", // already a heading
      "line before\n1 Introduction\n", // not standalone
      "\nresults\n", // lowercase is not a title
      "\nResult\n", // a figure panel label in deepseek.md, not a section
      "\nEvaluation\n", // ambiguous without a number
      "```\n\nResults\n\n```", // inside a code fence
      "$$\n\nConclusion\n\n$$", // inside display math
    ];
    for (const text of untouched) expect(promoteSectionHeadings(text)).toBe(text);
  });
});

describe("stripEvidenceMarkers", () => {
  it("removes the evidence ids the summary model leaves behind", () => {
    expect(stripEvidenceMarkers("Accuracy is 97% [E3].")).toBe("Accuracy is 97%.");
    expect(stripEvidenceMarkers("Shown here [E1, E2] and (G4) and 【E1】.")).toBe("Shown here and and.");
    expect(stripEvidenceMarkers("Zero width [\u200bE2]")).toBe("Zero width");
  });

  it("never merges paragraphs", () => {
    expect(stripEvidenceMarkers("First paragraph.\n\n[E2] Second paragraph.")).toBe("First paragraph.\n\n Second paragraph.");
  });

  it("keeps ordinary brackets and references", () => {
    expect(stripEvidenceMarkers("See [21] and (Fig. 3) and E3 alone.")).toBe("See [21] and (Fig. 3) and E3 alone.");
  });
});

describe("markUnverified", () => {
  it("turns the summary's mark into the badge link", () => {
    expect(markUnverified("0.221 ⚠[unverified] on OmniDocBench")).toBe(`0.221 [unverified](${UNVERIFIED_HREF}) on OmniDocBench`);
    expect(markUnverified("97%⚠[unverified]")).toBe(`97% [unverified](${UNVERIFIED_HREF})`);
  });
});

describe("linkifyCitations", () => {
  it("numbers chunks by first appearance and reuses the number", () => {
    expect(linkifyCitations("A [Ref: chunk_00012]. B [Ref: chunk_00003]. C [Ref: chunk_00012].")).toBe(
      `A [1](${CITE_HREF}chunk_00012). B [2](${CITE_HREF}chunk_00003). C [1](${CITE_HREF}chunk_00012).`,
    );
  });
});

describe("figureBlocks", () => {
  const manuscript = [
    "[OTHER]",
    "Small decorative image.",
    "",
    "<!-- image -->",
    "",
    "Title",
    "",
    "[RESULT_CHART]",
    "Two subplots of precision.",
    "[KV: 64 vis toks|Precision|600-700=96.5%]",
    "",
    "<!-- image -->",
    "",
    "Figure 1 | Caption.",
    "",
    "<!-- image -->",
  ].join("\n");

  it("numbers figures by Docling picture index, drops OTHER and keeps the description", () => {
    const out = figureBlocks(manuscript);
    expect(figures(out)).toEqual([
      { index: 1, tag: "RESULT_CHART", description: "Two subplots of precision." },
      { index: 2, tag: "FIGURE", description: "" },
    ]);
    expect(out).not.toContain("[OTHER]");
    expect(out).not.toContain("<!-- image -->");
    expect(out).not.toContain("[KV:");
    expect(out).toContain("Figure 1 | Caption.");
    expect(out).toContain("Title");
  });

  it("takes only a known figure tag as the description block", () => {
    const out = figureBlocks("Intro\n\n[BERT]\nis a model.\n\n<!-- image -->");
    expect(out).toContain("[BERT]\nis a model.");
    expect(figures(out)).toEqual([{ index: 0, tag: "FIGURE", description: "" }]);
  });

  it("removes stray KV lines and leaves text without images unchanged", () => {
    expect(figureBlocks("a\n[KV: x=1]\nb")).toBe("a\n\nb");
    expect(figureBlocks("plain text")).toBe("plain text");
  });
});

describe("parseFigureToken and figureLabel", () => {
  it("rejects malformed tokens", () => {
    expect(parseFigureToken("not json")).toBeNull();
    expect(parseFigureToken('{"tag":"X"}')).toBeNull();
    expect(parseFigureToken('{"index":3,"tag":"X"}')).toEqual({ index: 3, tag: "X", description: "" });
  });

  it("makes tags readable", () => {
    expect(figureLabel("RESULT_CHART")).toBe("Result chart");
    expect(figureLabel("ARCHITECTURE_DIAGRAM")).toBe("Architecture diagram");
  });
});

describe("escapeHtmlLike", () => {
  it("keeps angle-bracket tokens as text outside code and math", () => {
    expect(escapeHtmlLike("The <eos> token and List<int>.")).toBe("The &lt;eos> token and List&lt;int>.");
    expect(escapeHtmlLike("Code `<think>` stays.")).toBe("Code `<think>` stays.");
    expect(escapeHtmlLike("```\n<div>\n```")).toBe("```\n<div>\n```");
    expect(escapeHtmlLike("$$\na<b\n$$")).toBe("$$\na<b\n$$");
    expect(escapeHtmlLike("1 < 2 and a<=b")).toBe("1 < 2 and a<=b");
  });
});

describe("collapseBlankLines", () => {
  it("keeps at most one blank line", () => {
    expect(collapseBlankLines("a\n\n\n\nb\n\nc")).toBe("a\n\nb\n\nc");
  });
});

describe("prepareMarkdown", () => {
  it("summary: strips markers and marks unverified numbers, no citation chips", () => {
    expect(prepareMarkdown("### Results\r\nScore 0.9 [E2] ⚠[unverified] [Ref: chunk_00001]", "summary")).toBe(
      `### Results\nScore 0.9 [unverified](${UNVERIFIED_HREF}) [Ref: chunk_00001]`,
    );
  });

  it("chat: citation chips", () => {
    expect(prepareMarkdown("Yes [Ref: chunk_00001].", "chat")).toBe(`Yes [1](${CITE_HREF}chunk_00001).`);
  });

  it("manuscript: figures, headings and math", () => {
    const out = prepareMarkdown("Intro\n\n1 Introduction\n\n$$$$x$$$$\n\n<!-- image -->\n\n[E1] stays", "manuscript");
    expect(out).toContain("## 1 Introduction");
    expect(out).toContain("$$\nx\n$$");
    expect(figures(out)).toHaveLength(1);
    expect(out).toContain("[E1] stays"); // manuscripts are the paper's own text
  });
});

describe("headings", () => {
  it("slugifies", () => {
    expect(slugify("3.2.1. Architecture of DeepEncoder")).toBe("3-2-1-architecture-of-deepencoder");
    expect(slugify("Über Café")).toBe("uber-cafe");
    expect(slugify("***")).toBe("section");
  });

});

describe("classifyHref", () => {
  it("allows only http(s) and in-app links", () => {
    expect(classifyHref("https://arxiv.org/abs/1706.03762")).toBe("external");
    expect(classifyHref("/figures#picture-3")).toBe("internal");
    expect(classifyHref("#results")).toBe("internal");
    expect(classifyHref(UNVERIFIED_HREF)).toBe("unverified");
    expect(classifyHref(`${CITE_HREF}chunk_00012`)).toBe("citation");
    expect(classifyHref(`${CITE_HREF}../etc`)).toBe("text");
    expect(classifyHref("javascript:alert(1)")).toBe("text");
    expect(classifyHref("//evil.example")).toBe("text");
    expect(classifyHref("/\\evil.example")).toBe("text");
    expect(classifyHref("/%5Cevil.example")).toBe("text");
    expect(classifyHref("mailto:a@b.c")).toBe("text");
    expect(classifyHref(undefined)).toBe("text");
  });
});
