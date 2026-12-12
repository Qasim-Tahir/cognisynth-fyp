import { describe, expect, it } from "vitest";

import { assignHeadingIds, nodeText, remarkHeadingIds, uniqueId, type MdNode } from "./markdown-headings";

const text = (value: string): MdNode => ({ type: "text", value });
const heading = (depth: number, line: number, ...children: MdNode[]): MdNode => ({
  type: "heading",
  depth,
  children,
  position: { start: { line } },
});

describe("nodeText", () => {
  it("keeps underscores and inline code (the TOC text of `KV_cache`)", () => {
    expect(nodeText(heading(2, 1, text("The "), { type: "inlineCode", value: "KV_cache" }, text(" size")))).toBe(
      "The KV_cache size",
    );
  });
});

describe("uniqueId", () => {
  it("never repeats an id, even against a literal numbered title", () => {
    const used = new Set<string>();
    expect(uniqueId("results-2", used)).toBe("results-2");
    expect(uniqueId("results", used)).toBe("results");
    expect(uniqueId("results", used)).toBe("results-3");
  });
});

describe("assignHeadingIds", () => {
  it("covers every heading node (ATX, setext, nested) in document order", () => {
    const tree: MdNode = {
      type: "root",
      children: [
        heading(1, 1, text("Title")), // setext and ATX parse to the same node type
        { type: "list", children: [{ type: "listItem", children: [heading(3, 4, text("Inside a list"))] }] },
        heading(2, 7, { type: "emphasis", children: [text("Results")] }),
        heading(2, 9, text("Results")),
      ],
    };
    expect(assignHeadingIds(tree)).toEqual([
      { level: 1, text: "Title", id: "title", line: 1 },
      { level: 3, text: "Inside a list", id: "inside-a-list", line: 4 },
      { level: 2, text: "Results", id: "results", line: 7 },
      { level: 2, text: "Results", id: "results-2", line: 9 },
    ]);
    const first = tree.children?.[0];
    expect(first?.data?.hProperties?.id).toBe("title");
  });

  it("the plugin hands the list to its sink", () => {
    const sink = { headings: [] as ReturnType<typeof assignHeadingIds> };
    remarkHeadingIds(sink)({ type: "root", children: [heading(2, 3, text("Method"))] });
    expect(sink.headings.map((h) => h.id)).toEqual(["method"]);
  });
});
