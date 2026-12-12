import { describe, expect, it } from "vitest";

import type { HeadingEntry } from "@/lib/markdown-headings";

import { buildToc, pickActiveId } from "./toc";

const h = (level: number, text: string, id = text.toLowerCase().replace(/\W+/g, "-")): HeadingEntry => ({
  level,
  text,
  id,
  line: 0,
});

describe("buildToc", () => {
  it("keeps levels 1 to 3 in order and indents by enclosing headings", () => {
    const toc = buildToc([
      h(1, "Title"),
      h(2, "1 Introduction"),
      h(3, "1.1 Motivation"),
      h(3, "1.2 Contributions"),
      h(2, "2 Method"),
      h(4, "Not listed"),
      h(3, "2.1 Encoder"),
    ]);
    expect(toc.map((t) => [t.text, t.depth])).toEqual([
      ["Title", 0],
      ["1 Introduction", 1],
      ["1.1 Motivation", 2],
      ["1.2 Contributions", 2],
      ["2 Method", 1],
      ["2.1 Encoder", 2],
    ]);
  });

  it("starts at depth 0 when there is no title heading", () => {
    const toc = buildToc([h(2, "Abstract"), h(2, "Introduction"), h(3, "Setup")]);
    expect(toc.map((t) => t.depth)).toEqual([0, 0, 1]);
  });

  it("does not leave a gap when a level is skipped, and returns to the right depth", () => {
    const toc = buildToc([h(1, "A"), h(3, "B"), h(2, "C"), h(3, "D"), h(1, "E")]);
    expect(toc.map((t) => t.depth)).toEqual([0, 1, 1, 2, 0]);
  });

  it("drops empty headings and collapses whitespace; keeps ids and levels", () => {
    const toc = buildToc([h(2, "   ", "x"), h(2, "Two\n  words", "two-words")]);
    expect(toc).toEqual([{ id: "two-words", text: "Two words", level: 2, depth: 0 }]);
    expect(buildToc([])).toEqual([]);
  });
});

describe("pickActiveId", () => {
  const ids = ["a", "b", "c"];

  it("is the last heading that has reached the offset", () => {
    expect(pickActiveId(ids, [-500, -20, 400], 100)).toBe("b");
    expect(pickActiveId(ids, [-500, -400, 90], 100)).toBe("c");
  });

  it("is the first heading before any has been reached, and null with none", () => {
    expect(pickActiveId(ids, [300, 600, 900], 100)).toBe("a");
    expect(pickActiveId([], [], 100)).toBeNull();
  });

  it("is the last heading when the page is scrolled to its end", () => {
    expect(pickActiveId(ids, [-900, -400, 500], 100, true)).toBe("c");
    expect(pickActiveId(ids, [-900, -400, 500], 100, false)).toBe("b");
    expect(pickActiveId([], [], 100, true)).toBeNull();
  });

  it("counts a heading sitting at the scroll margin as reached (a clicked link)", () => {
    // <main> top 56 + scroll-margin 80 = 136; the browser leaves the heading at 136 (+ rounding).
    expect(pickActiveId(ids, [-500, 136, 700], 136 + 4)).toBe("b");
    expect(pickActiveId(ids, [-500, 136.4, 700], 136 + 4)).toBe("b");
  });

  it("skips headings missing from the page", () => {
    expect(pickActiveId(ids, [-10, Infinity, Infinity], 100)).toBe("a");
    expect(pickActiveId(ids, [Infinity, -10, 500], 100)).toBe("b");
  });
});
