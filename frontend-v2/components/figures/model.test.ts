import { describe, expect, it } from "vitest";

import { figureHref } from "@/lib/nav";

import {
  figureAnchor,
  figureTitle,
  indexFromHash,
  isLongDescription,
  pagesLabel,
  parseFigures,
  sortFigures,
  stepIndex,
  type FigureItem,
} from "./model";

const raw = (picture_index: number | undefined, over: Record<string, unknown> = {}) => ({
  url: `/api/run-image/pic_${picture_index}.png?runId=r&paperSha256=s`,
  tag: "DIAGRAM",
  label: "A diagram.",
  pages: [2],
  picture_index,
  ...over,
});

describe("parseFigures", () => {
  it("rejects anything that is not a figures answer", () => {
    expect(parseFigures(null)).toBeNull();
    expect(parseFigures({ images: "x" })).toBeNull();
    expect(parseFigures({})).toBeNull();
  });

  it("returns an empty list for a paper without figures", () => {
    expect(parseFigures({ images: [] })).toEqual([]);
  });

  it("drops OTHER pictures and entries without a url", () => {
    const figures = parseFigures({ images: [raw(1, { tag: "OTHER" }), raw(2), { tag: "CHART" }, 7] });
    expect(figures?.map((f) => f.pictureIndex)).toEqual([2]);
  });

  it("numbers by picture_index, not by position after filtering", () => {
    // pictures 0 and 2 are logos; the first remaining figure is still picture 3, not "figure 1"
    const figures = parseFigures({ images: [raw(5), raw(0, { tag: "OTHER" }), raw(3), raw(2, { tag: "OTHER" })] });
    expect(figures?.map((f) => f.pictureIndex)).toEqual([3, 5]);
    expect(figures?.map(figureTitle)).toEqual(["Picture 3", "Picture 5"]);
  });

  it("keeps the url as the server sent it", () => {
    const [figure] = parseFigures({ images: [raw(4)] }) ?? [];
    expect(figure.url).toBe("/api/run-image/pic_4.png?runId=r&paperSha256=s");
    expect(figure.tag).toBe("DIAGRAM");
    expect(figure.pages).toEqual([2]);
  });

  it("tolerates missing fields", () => {
    const [figure] = parseFigures({ images: [{ url: "/api/run-image/x.png" }] }) ?? [];
    expect(figure).toMatchObject({ tag: "FIGURE", label: "", pages: [], pictureIndex: null });
    expect(figureTitle(figure)).toBe("Figure");
  });
});

describe("sortFigures", () => {
  const f = (pictureIndex: number | null, label = ""): FigureItem => ({ url: "/u", tag: "T", label, pages: [], pictureIndex });

  it("orders by picture index with unnumbered ones last, in their own order", () => {
    const sorted = sortFigures([f(null, "a"), f(9), f(null, "b"), f(2)]);
    expect(sorted.map((x) => x.pictureIndex)).toEqual([2, 9, null, null]);
    expect(sorted.slice(2).map((x) => x.label)).toEqual(["a", "b"]);
  });

  it("does not mutate its input", () => {
    const input = [f(3), f(1)];
    sortFigures(input);
    expect(input.map((x) => x.pictureIndex)).toEqual([3, 1]);
  });
});

describe("anchors", () => {
  it("matches figureHref, so manuscript links land on the card", () => {
    expect(figureHref(9)).toBe(`/figures#${figureAnchor(9)}`);
  });

  it("reads the picture index from a hash", () => {
    expect(indexFromHash("#picture-9")).toBe(9);
    expect(indexFromHash("#picture-0")).toBe(0);
    expect(indexFromHash("#picture-")).toBeNull();
    expect(indexFromHash("#picture-1x")).toBeNull();
    expect(indexFromHash("")).toBeNull();
  });
});

describe("helpers", () => {
  it("steps around the ring", () => {
    expect(stepIndex(0, 1, 3)).toBe(1);
    expect(stepIndex(2, 1, 3)).toBe(0);
    expect(stepIndex(0, -1, 3)).toBe(2);
    expect(stepIndex(0, 1, 1)).toBe(0);
    expect(stepIndex(0, 1, 0)).toBe(0);
  });

  it("flags long descriptions and labels pages", () => {
    expect(isLongDescription("short")).toBe(false);
    expect(isLongDescription("x".repeat(400))).toBe(true);
    expect(pagesLabel([])).toBe("");
    expect(pagesLabel([13])).toBe("p. 13");
    expect(pagesLabel([4, 5])).toBe("pp. 4, 5");
  });
});
