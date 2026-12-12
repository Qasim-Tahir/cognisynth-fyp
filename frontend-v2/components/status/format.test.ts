import { describe, expect, it } from "vitest";

import { currentStage, formatUptime } from "./format";

describe("formatUptime", () => {
  it("uses the two largest units", () => {
    expect(formatUptime(0)).toBe("0s");
    expect(formatUptime(59)).toBe("59s");
    expect(formatUptime(125)).toBe("2m 5s");
    expect(formatUptime(9939)).toBe("2h 45m");
    expect(formatUptime(200000)).toBe("2d 7h");
  });

  it("reads bad input as unknown", () => {
    expect(formatUptime(-1)).toBe("unknown");
    expect(formatUptime(Number.NaN)).toBe("unknown");
  });
});

describe("currentStage", () => {
  const stages = [
    { id: "parse", label: "Parsing PDF", status: "done" },
    { id: "graph", label: "Building graph", status: "running" },
    { id: "summary", label: "Summarising", status: "pending" },
  ];

  it("names the running stage and its step counter", () => {
    expect(currentStage({ stages })).toBe("Building graph");
    expect(currentStage({ stages, step: { label: "chunks", done: 12, total: 40 } })).toBe("Building graph (12/40)");
  });

  it("is null when nothing runs", () => {
    expect(currentStage(null)).toBeNull();
    expect(currentStage({ stages: stages.map((s) => ({ ...s, status: "done" })) })).toBeNull();
  });
});
