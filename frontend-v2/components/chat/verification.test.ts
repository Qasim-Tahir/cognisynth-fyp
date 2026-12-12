import { describe, expect, it } from "vitest";

import { CLIP, clip, plural, verificationView } from "./verification";

const checks = { claims: 3, supported: 3, flagged: 0, unchecked: 0 };

describe("verificationView", () => {
  it("shows nothing for answers without a verdict", () => {
    expect(verificationView({})).toEqual({ kind: "none" });
  });

  it("supported: every claim checked", () => {
    expect(verificationView({ verified: true, checks })).toEqual({
      kind: "supported",
      text: "All 3 sentences checked against their cited sources.",
    });
    expect(verificationView({ verified: true, checks: { ...checks, claims: 1 } })).toMatchObject({
      text: "All 1 sentence checked against their cited sources.",
    });
    expect(verificationView({ verified: true })).toMatchObject({ kind: "supported", text: expect.stringMatching(/Every cited sentence/) });
  });

  it("partial: unchecked claims, with the reason it is partial", () => {
    const unchecked = [{ claim: "A claim", reason: "no citation" }];
    expect(verificationView({ verified: null, checks: { claims: 4, supported: 2, flagged: 0, unchecked: 2 }, unchecked })).toEqual({
      kind: "partial",
      text: "Partly verified: 2 of 4 sentences checked and supported.",
      unchecked,
    });
    expect(verificationView({ verified: null, checks: { claims: 0, supported: 0, flagged: 0, unchecked: 0 } })).toMatchObject({
      text: "Not verified: the answer makes no claims that cite a source.",
    });
    expect(verificationView({ verified: null })).toMatchObject({ text: "Not verified: the checking model was unavailable." });
  });

  it("flagged: lists the unsupported sentences", () => {
    const flags = [{ claim: "X is 5", reason: "source says 4" }];
    expect(verificationView({ verified: false, flags, checks })).toEqual({
      kind: "flagged",
      text: "1 sentence not supported by the cited source",
      flags,
      unchecked: [],
    });
  });

  it("flags win over a null verdict", () => {
    expect(verificationView({ verified: null, flags: [{ claim: "c" }, { claim: "d" }] })).toMatchObject({
      kind: "flagged",
      text: "2 sentences not supported by the cited source",
    });
  });
});

describe("helpers", () => {
  it("pluralises and clips", () => {
    expect(plural(1, "sentence")).toBe("1 sentence");
    expect(plural(0, "sentence")).toBe("0 sentences");
    expect(clip("short")).toBe("short");
    expect(clip("x".repeat(CLIP + 10))).toHaveLength(CLIP + 1);
  });
});
