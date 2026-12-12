import { describe, expect, it } from "vitest";

import { EMPTY_HISTORY, backIndex, forwardIndex, moveTo, visit } from "./selection-history";

describe("selection history", () => {
  it("records steps and ignores re-opening the current entity", () => {
    let h = visit(EMPTY_HISTORY, "a");
    expect(visit(h, "a")).toBe(h);
    h = visit(visit(h, "b"), "c");
    expect(h).toEqual({ stack: ["a", "b", "c"], index: 2 });
  });

  it("goes back one step while an entity is open", () => {
    const h = { stack: ["a", "b", "c"], index: 2 };
    expect(backIndex(h, true)).toBe(1);
    expect(backIndex({ stack: ["a"], index: 0 }, true)).toBeNull();
    expect(backIndex(EMPTY_HISTORY, false)).toBeNull();
  });

  it("returns to the entity that was open after Close", () => {
    expect(backIndex({ stack: ["a", "b"], index: 1 }, false)).toBe(1);
  });

  it("goes forward only when there is a later step, and drops it after a new visit", () => {
    let h = moveTo({ stack: ["a", "b", "c"], index: 2 }, 0);
    expect(forwardIndex(h)).toBe(1);
    h = visit(h, "z");
    expect(h).toEqual({ stack: ["a", "z"], index: 1 });
    expect(forwardIndex(h)).toBeNull();
  });
});
