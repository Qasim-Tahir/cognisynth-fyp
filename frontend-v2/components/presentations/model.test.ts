import { describe, expect, it } from "vitest";

import {
  citedSources,
  coreSlides,
  displayText,
  isOldFormat,
  isPresenterNotes,
  matchesRun,
  parseListing,
  parseResult,
  readStored,
  reconcile,
  slideCount,
  slideSummary,
  sourceHeading,
  sourceLocations,
  toStored,
  versionToRestore,
  versionsForProfile,
} from "./model";
import { IDENTITY, rawDeck, rawVersion } from "./test-fixtures";

const deck = (over = {}) => {
  const parsed = parseResult(rawDeck(over));
  if (!parsed) throw new Error("fixture must parse");
  return parsed;
};

describe("parseResult", () => {
  it("reads a deck and normalises missing fields", () => {
    const result = deck();
    expect(result.version).toBe("v1");
    expect(result.plan.slides).toHaveLength(3);
    expect(result.recovered).toBe(false);
  });

  it("rejects answers that are not decks", () => {
    expect(parseResult(null)).toBeNull();
    expect(parseResult({})).toBeNull();
    expect(parseResult({ version: "v", plan: { run_id: "r", paper_sha256: "s" } })).toBeNull(); // no slides
    expect(parseResult({ ...rawDeck(), version: "" })).toBeNull();
  });

  it("skips malformed slides and sources instead of failing", () => {
    const raw = rawDeck();
    const result = parseResult({ ...raw, plan: { ...raw.plan, slides: [...raw.plan.slides, { title: "no id" }, 3] }, sources: [null] });
    expect(result?.plan.slides).toHaveLength(3);
    expect(result?.sources).toEqual([]);
  });
});

describe("parseListing", () => {
  it("reads the versions and the newest deck", () => {
    const listing = parseListing({ paper: {}, versions: [rawVersion("v1", "short")], result: rawDeck() });
    expect(listing?.versions).toHaveLength(1);
    expect(listing?.result?.version).toBe("v1");
  });

  it("allows no deck for the profile", () => {
    expect(parseListing({ versions: [], result: null })?.result).toBeNull();
  });

  it("rejects a listing whose deck is unreadable or whose versions are missing", () => {
    expect(parseListing({ versions: [], result: { version: "v" } })).toBeNull();
    expect(parseListing({ result: null })).toBeNull();
    expect(parseListing(undefined)).toBeNull();
  });
});

describe("identity", () => {
  it("needs both run_id and paper_sha256 to match", () => {
    expect(matchesRun(deck(), IDENTITY)).toBe(true);
    expect(matchesRun(deck({ run_id: "run-b" }), IDENTITY)).toBe(false);
    expect(matchesRun(deck({ paper_sha256: "sha-b" }), IDENTITY)).toBe(false);
    expect(matchesRun(deck(), null)).toBe(false);
  });
});

describe("outline text", () => {
  it("strips evidence markers and zero-width characters", () => {
    expect(displayText("We compress [E1] contexts (G2) .")).toBe("We compress contexts.");
    expect(displayText("a​b [E1, 2]")).toBe("ab");
  });

  it("prefers display_text, then the statement, then the takeaway", () => {
    const [title, method] = deck().plan.slides;
    expect(slideSummary(title)).toBe("A Paper");
    expect(slideSummary(method)).toBe("We compress contexts.");
    expect(slideSummary({ ...method, statements: [{ text: "raw", display_text: "shown [E1]" }] })).toBe("shown");
  });

  it("lists core slides and only the sources they cite", () => {
    const result = deck();
    const slides = coreSlides(result);
    expect(slides.map((s) => s.id)).toEqual(["s1", "s2"]);
    expect(citedSources(result, slides).map((s) => s.id)).toEqual(["src-1"]);
  });

  it("describes a source", () => {
    const [one, two] = deck().sources;
    expect(sourceHeading(one)).toBe("Method");
    expect(sourceHeading(two)).toBe("Source passage · citation mapping incomplete");
    expect(sourceLocations(one)).toBe("chunk_1 · Method · pages 2, 3");
    expect(sourceLocations(two)).toBe("");
  });
});

describe("format and versions", () => {
  it("flags decks in an older format", () => {
    const raw = rawDeck();
    const withStyle = (notes_style?: string) => parseResult({ ...raw, report: { ...raw.report, notes_style } });
    expect(isOldFormat(deck())).toBe(false);
    // every presenter-v<N> style is current: the saved Attention deck reports presenter-v2
    expect(isOldFormat(withStyle("presenter-v1")!)).toBe(false);
    expect(isOldFormat(withStyle("presenter-v2")!)).toBe(false);
    expect(isPresenterNotes("presenter-v10")).toBe(true);
    // the audit style and a missing style predate presenter notes
    expect(isOldFormat(withStyle("archive-audit")!)).toBe(true);
    expect(isOldFormat(withStyle(undefined)!)).toBe(true);
    expect(isPresenterNotes("presenter-vx")).toBe(false);
    const appendix = parseResult({ ...raw, report: { ...raw.report, appendix_slides: 2 } });
    expect(appendix && isOldFormat(appendix)).toBe(true);
    expect(appendix && slideCount(appendix)).toBe(4);
  });

  it("filters versions by profile", () => {
    const versions = [rawVersion("a", "short"), rawVersion("b", "standard")].map((v) => ({ ...v }));
    expect(versionsForProfile(versions, "short").map((v) => v.version)).toEqual(["a"]);
  });
});

describe("remembered choice", () => {
  it("stores only the profile and the version id", () => {
    const stored = toStored("short", "v1");
    expect(stored).toEqual({ v: 1, profile: "short", version: "v1" });
    expect(readStored(JSON.parse(JSON.stringify(stored)))).toEqual(stored);
    expect(JSON.stringify(stored).length).toBeLessThan(80);
  });

  it("remembers a profile that has no deck", () => {
    expect(readStored(toStored("standard", null))).toEqual({ v: 1, profile: "standard", version: null });
  });

  it("ignores junk", () => {
    expect(readStored(null)).toBeNull();
    expect(readStored({ v: 2, profile: "short", version: "v1" })).toBeNull();
    expect(readStored({ v: 1, profile: "nope", version: "v1" })).toBeNull();
    // the older format stored the whole deck; its profile survives, the deck does not
    expect(readStored({ v: 1, profile: "short", result: rawDeck() })).toEqual({ v: 1, profile: "short", version: null });
    expect(readStored({ v: 1, profile: "short", version: 7 })?.version).toBeNull();
  });
});

describe("versionToRestore", () => {
  const listing = parseListing({
    versions: [rawVersion("v2", "short"), rawVersion("v1", "short"), rawVersion("s1", "standard")],
    result: rawDeck({ version: "v2" }),
  })!;

  it("restores a remembered version that is saved and not already shown", () => {
    expect(versionToRestore(toStored("short", "v1"), "short", listing)).toBe("v1");
  });

  it("does nothing when it is the newest, unknown, another profile's or absent", () => {
    expect(versionToRestore(toStored("short", "v2"), "short", listing)).toBeNull();
    expect(versionToRestore(toStored("short", "gone"), "short", listing)).toBeNull();
    expect(versionToRestore(toStored("short", "s1"), "short", listing)).toBeNull();
    expect(versionToRestore(toStored("standard", "v1"), "short", listing)).toBeNull();
    expect(versionToRestore(toStored("short", null), "short", listing)).toBeNull();
    expect(versionToRestore(null, "short", listing)).toBeNull();
  });
});

describe("reconcile", () => {
  const newest = deck({ version: "v2" });
  const listing = parseListing({ versions: [rawVersion("v1", "short"), rawVersion("v2", "short")], result: rawDeck({ version: "v2" }) });

  it("keeps the deck on screen when it is still a saved version", () => {
    expect(reconcile(deck({ version: "v1" }), "short", listing!)?.version).toBe("v1");
  });

  it("falls back to the newest saved deck", () => {
    expect(reconcile(null, "short", listing!)?.version).toBe(newest.version);
    expect(reconcile(deck({ version: "gone" }), "short", listing!)?.version).toBe("v2");
    expect(reconcile(deck({ version: "v1", profile: "standard" }), "short", listing!)?.version).toBe("v2");
  });

  it("shows nothing when the profile has no saved deck", () => {
    expect(reconcile(null, "standard", parseListing({ versions: [], result: null })!)).toBeNull();
  });
});
