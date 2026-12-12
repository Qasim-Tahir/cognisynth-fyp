import { describe, expect, it } from "vitest";

import type { SavedPaper } from "./api";
import {
  MAX_UPLOAD_BYTES,
  MAX_UPLOAD_MB,
  findLibraryMatch,
  formatFileSize,
  formatRunDate,
  isPdf,
  sha256Hex,
  validatePdf,
} from "./upload-file";

function run(id: string, sha: string, extra: Partial<SavedPaper> = {}): SavedPaper {
  return { run_id: id, paper_sha256: sha, status: "complete", title: id, ...extra };
}

describe("isPdf / validatePdf", () => {
  it("accepts the PDF MIME type", () => {
    expect(isPdf({ name: "paper", type: "application/pdf" })).toBe(true);
  });

  it("accepts a .pdf name when the browser reports no type", () => {
    expect(isPdf({ name: "Paper.PDF", type: "" })).toBe(true);
    expect(isPdf({ name: "paper.pdf", type: "application/octet-stream" })).toBe(true);
  });

  it("rejects everything else, with a message naming the file", () => {
    expect(isPdf({ name: "notes.txt", type: "text/plain" })).toBe(false);
    expect(isPdf({ name: "paper.pdf.exe", type: "" })).toBe(false);
    const check = validatePdf({ name: "photo.png", type: "image/png", size: 10 });
    expect(check.ok).toBe(false);
    if (!check.ok) expect(check.message).toContain("photo.png");
  });

  it("rejects a file over the server's limit, naming both sizes, and accepts one at the limit", () => {
    const over = validatePdf({ name: "big.pdf", type: "application/pdf", size: MAX_UPLOAD_BYTES + 1 });
    expect(over.ok).toBe(false);
    if (!over.ok) {
      expect(over.message).toContain("big.pdf");
      expect(over.message).toContain(`${MAX_UPLOAD_MB} MB`);
    }
    expect(validatePdf({ name: "ok.pdf", type: "application/pdf", size: MAX_UPLOAD_BYTES })).toEqual({ ok: true });
  });

  it("rejects an empty PDF", () => {
    expect(validatePdf({ name: "a.pdf", type: "application/pdf", size: 0 }).ok).toBe(false);
    expect(validatePdf({ name: "a.pdf", type: "application/pdf", size: 1 })).toEqual({ ok: true });
  });
});

describe("formatFileSize", () => {
  it("picks the unit", () => {
    expect(formatFileSize(0)).toBe("0 B");
    expect(formatFileSize(1023)).toBe("1023 B");
    expect(formatFileSize(1536)).toBe("1.5 KB");
    expect(formatFileSize(2.5 * 1024 * 1024)).toBe("2.50 MB");
    expect(formatFileSize(3 * 1024 ** 3)).toBe("3.00 GB");
  });

  it("returns nothing for a size it can't show", () => {
    expect(formatFileSize(-1)).toBe("");
    expect(formatFileSize(Number.NaN)).toBe("");
  });
});

describe("sha256Hex", () => {
  it("hashes the bytes to lowercase hex", async () => {
    const blob = new Blob(["abc"]);
    expect(await sha256Hex(blob)).toBe("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  });

  it("returns null when the file can't be read", async () => {
    const broken = { arrayBuffer: async () => Promise.reject(new Error("gone")) };
    expect(await sha256Hex(broken)).toBeNull();
  });
});

describe("findLibraryMatch", () => {
  const sha = "a".repeat(64);

  it("returns null for an unknown hash or no hash", () => {
    const library = [run("r1", sha)];
    expect(findLibraryMatch(library, "b".repeat(64))).toBeNull();
    expect(findLibraryMatch(library, null)).toBeNull();
    expect(findLibraryMatch([], sha)).toBeNull();
  });

  it("matches by hash only, ignoring case", () => {
    const library = [run("other", "c".repeat(64)), run("r1", sha)];
    expect(findLibraryMatch(library, sha.toUpperCase())?.run_id).toBe("r1");
  });

  it("prefers a complete run over a newer partial one, then the newest", () => {
    const library = [
      run("partial-new", sha, { research_complete: false, completed_at: "2026-10-14T10:00:00Z" }),
      run("full-old", sha, { research_complete: true, completed_at: "2026-10-01T10:00:00Z" }),
      run("full-new", sha, { research_complete: true, completed_at: "2026-10-10T10:00:00Z" }),
    ];
    expect(findLibraryMatch(library, sha)?.run_id).toBe("full-new");
  });
});

describe("formatRunDate", () => {
  it("is empty without a valid date", () => {
    expect(formatRunDate({})).toBe("");
    expect(formatRunDate({ completed_at: "not a date" })).toBe("");
  });

  it("falls back to started_at and names the year", () => {
    expect(formatRunDate({ started_at: "2026-10-15T12:00:00Z" })).toContain("2026");
  });
});
