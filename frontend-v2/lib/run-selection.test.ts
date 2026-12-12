import { describe, expect, it } from "vitest";

import type { SavedPaper } from "./api";
import { chooseRun, hasNewerLiveRun, sameRun } from "./run-selection";

const run = (id: string, sha = id): SavedPaper => ({
  run_id: `${id}-run`,
  paper_sha256: `${sha}-sha`,
  status: "complete",
  title: `Paper ${id}`,
});
const [newest, middle, oldest] = [run("c"), run("b"), run("a")];
const runs = [newest, middle, oldest];
const live = (r: SavedPaper) => ({ run_id: r.run_id, paper_sha256: r.paper_sha256, status: "complete" });

describe("sameRun", () => {
  it("needs both the run id and the PDF hash", () => {
    expect(sameRun(newest, { ...newest })).toBe(true);
    expect(sameRun(newest, { run_id: newest.run_id, paper_sha256: "other" })).toBe(false);
    expect(sameRun(null, newest)).toBe(false);
  });
});

describe("chooseRun", () => {
  it("prefers the requested, then the stored, then the live, then the newest run", () => {
    expect(chooseRun(runs, { requested: oldest, stored: middle, live: live(newest) })).toBe(oldest);
    expect(chooseRun(runs, { stored: middle, live: live(oldest) })).toBe(middle);
    expect(chooseRun(runs, { live: live(oldest) })).toBe(oldest);
    expect(chooseRun(runs, {})).toBe(newest);
  });

  it("skips identities that are not in the library", () => {
    const gone = run("gone");
    expect(chooseRun(runs, { requested: gone, stored: gone, live: live(gone) })).toBe(newest);
    // Same run id with a different PDF hash is a different paper.
    expect(chooseRun(runs, { stored: { run_id: middle.run_id, paper_sha256: "x" } })).toBe(newest);
  });

  it("returns null for an empty library", () => {
    expect(chooseRun([], { stored: middle })).toBeNull();
  });
});

describe("hasNewerLiveRun", () => {
  it("is true only when the live pointer moved to another selectable run", () => {
    expect(hasNewerLiveRun(runs, oldest, oldest.run_id, live(newest))).toBe(true);
    expect(hasNewerLiveRun(runs, oldest, newest.run_id, live(newest))).toBe(false); // already seen
    expect(hasNewerLiveRun(runs, newest, oldest.run_id, live(newest))).toBe(false); // already selected
    expect(hasNewerLiveRun(runs, oldest, oldest.run_id, null)).toBe(false);
    expect(hasNewerLiveRun(runs, oldest, oldest.run_id, live(run("running")))).toBe(false); // not in library
  });
});
