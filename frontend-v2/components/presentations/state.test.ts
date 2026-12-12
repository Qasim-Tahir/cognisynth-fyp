import { describe, expect, it } from "vitest";

import { parseListing, parseResult, parseVersions, type PresentationResult } from "./model";
import { RequestGate, initialState, reducer } from "./state";
import { rawDeck, rawVersion } from "./test-fixtures";

const deck = (over = {}): PresentationResult => {
  const parsed = parseResult(rawDeck(over));
  if (!parsed) throw new Error("fixture must parse");
  return parsed;
};

describe("reducer", () => {
  it("starts in the listing state", () => {
    expect(initialState("standard", null)).toMatchObject({ profile: "standard", busy: "listing", result: null, error: null });
  });

  it("changing profile clears versions and a deck of another profile, and reloads the listing", () => {
    const state = { ...initialState("short", deck()), busy: null, versions: parseVersions([rawVersion("v1", "short")]) };
    const next = reducer(state, { type: "profile", profile: "standard" });
    expect(next).toMatchObject({ profile: "standard", versions: [], result: null, busy: "listing" });
    expect(reducer(next, { type: "profile", profile: "standard" })).toBe(next);
  });

  it("applies the listing of the selected profile and ignores a late answer for another", () => {
    const state = initialState("short", null);
    const listing = parseListing({ versions: [rawVersion("v1", "short")], result: rawDeck() })!;
    const loaded = reducer(state, { type: "listing_loaded", profile: "short", listing });
    expect(loaded).toMatchObject({ busy: null, result: { version: "v1" } });
    expect(loaded.versions).toHaveLength(1);
    expect(reducer(state, { type: "listing_loaded", profile: "standard", listing })).toBe(state);
  });

  it("keeps only the selected profile's versions (the API lists every profile's)", () => {
    const mixed = [rawVersion("a", "short"), rawVersion("b", "standard"), rawVersion("c", "short")];
    const listing = parseListing({ versions: mixed, result: rawDeck() })!;
    const loaded = reducer(initialState("short", null), { type: "listing_loaded", profile: "short", listing });
    expect(loaded.versions.map((v) => v.version)).toEqual(["a", "c"]);
    const built = reducer({ ...loaded, busy: "building" }, { type: "generated", result: deck({ version: "d" }), versions: parseVersions([...mixed, rawVersion("d", "short")]) });
    expect(built.versions.map((v) => v.version)).toEqual(["a", "c", "d"]);
  });

  it("ignores a loaded or generated deck of another profile", () => {
    const state = { ...initialState("standard", null), busy: "version" as const };
    expect(reducer(state, { type: "version_loaded", result: deck({ profile: "short" }) })).toMatchObject({ busy: null, result: null });
    expect(reducer(state, { type: "generated", result: deck({ profile: "short" }), versions: null })).toMatchObject({ busy: null, result: null });
    expect(reducer(state, { type: "version_loaded", result: deck({ profile: "standard", version: "s" }) }).result?.version).toBe("s");
  });

  it("keeps the remembered deck when it is still a saved version", () => {
    const state = initialState("short", deck({ version: "v1" }));
    const listing = parseListing({
      versions: [rawVersion("v1", "short"), rawVersion("v2", "short")],
      result: rawDeck({ version: "v2" }),
    })!;
    expect(reducer(state, { type: "listing_loaded", profile: "short", listing }).result?.version).toBe("v1");
  });

  it("builds: busy, then the deck and versions; a failure keeps the deck and records the error", () => {
    const base = { ...initialState("short", deck({ version: "old" })), busy: null } as ReturnType<typeof initialState>;
    const building = reducer({ ...base, error: new Error("earlier") }, { type: "started", busy: "building" });
    expect(building).toMatchObject({ busy: "building", error: null });
    const done = reducer(building, { type: "generated", result: deck({ version: "new" }), versions: parseVersions([rawVersion("new", "short")]) });
    expect(done).toMatchObject({ busy: null, result: { version: "new" } });
    expect(done.versions).toHaveLength(1);
    const stale = reducer(building, { type: "generated", result: deck({ version: "new" }), versions: null });
    expect(stale.versions).toEqual(base.versions);
    const failed = reducer(building, { type: "failed", error: new Error("nope") });
    expect(failed).toMatchObject({ busy: null, result: { version: "old" } });
    expect((failed.error as Error).message).toBe("nope");
    expect(reducer(failed, { type: "dismiss_error" }).error).toBeNull();
  });

  it("loads a chosen version and finishes downloads", () => {
    const state = reducer(initialState("short", null), { type: "started", busy: "version" });
    expect(reducer(state, { type: "version_loaded", result: deck({ version: "v3" }) })).toMatchObject({
      busy: null,
      result: { version: "v3" },
    });
    expect(reducer({ ...state, busy: "downloading" }, { type: "downloaded" }).busy).toBeNull();
  });

  it("a failed listing stops the spinner and shows the error", () => {
    const next = reducer(initialState("short", null), { type: "listing_failed", error: new Error("x") });
    expect(next.busy).toBeNull();
    expect(next.error).toBeInstanceOf(Error);
  });
});

describe("RequestGate", () => {
  it("only the newest request is current", () => {
    const gate = new RequestGate();
    const first = gate.begin();
    expect(gate.isCurrent(first)).toBe(true);
    const second = gate.begin();
    expect(gate.isCurrent(first)).toBe(false);
    expect(gate.isCurrent(second)).toBe(true);
  });
});
