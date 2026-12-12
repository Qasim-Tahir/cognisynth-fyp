import { describe, expect, it } from "vitest";

import { expectObject } from "./use-server-status";

describe("expectObject", () => {
  it("passes a JSON object through", () => {
    const body = { status: "ok" };
    expect(expectObject(body)).toBe(body);
  });

  it("rejects bodies that are not an object (an HTML page, null, an array, a number)", () => {
    for (const body of ["<!doctype html><html></html>", null, [], 3, undefined]) {
      expect(() => expectObject(body)).toThrow(/can't read/);
    }
  });
});
