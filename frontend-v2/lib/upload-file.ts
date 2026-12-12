// Pure helpers for the upload page: which files it accepts, how it shows a size, the
// browser-side SHA-256 of a PDF and the match against the saved-run library.

import type { SavedPaper } from "./api";

export type FileCheck = { ok: true } | { ok: false; message: string };

/** The parts of a File the checks read (so tests need no File). */
export interface FileLike {
  name: string;
  type: string;
  size: number;
}

/**
 * The server's upload limit. server.js reads `MAX_UPLOAD_MB` (default 50) into its multer
 * `limits.fileSize` and answers 413 above it; the browser cannot ask for it, so this
 * repeats the default and rejects a bigger file before a long upload starts.
 */
export const MAX_UPLOAD_MB = 50;
export const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024;

/** True for `application/pdf`, or for a `.pdf` name when the browser reports no usable type. */
export function isPdf(file: Pick<FileLike, "name" | "type">): boolean {
  if (file.type === "application/pdf") return true;
  return /\.pdf$/i.test(file.name.trim());
}

/** Only PDFs go to the pipeline (the server also checks the %PDF- signature). */
export function validatePdf(file: FileLike): FileCheck {
  if (!isPdf(file)) {
    return { ok: false, message: `"${file.name}" is not a PDF. Choose a file ending in .pdf.` };
  }
  if (file.size === 0) {
    return { ok: false, message: `"${file.name}" is empty.` };
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    return { ok: false, message: `"${file.name}" is ${formatFileSize(file.size)}; the limit is ${MAX_UPLOAD_MB} MB.` };
  }
  return { ok: true };
}

/** 0 B, 512 B, 1.5 KB, 2.34 MB. Binary units, as file managers show them. */
export function formatFileSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

/**
 * Lowercase hex SHA-256 of the file's bytes, or null when the browser has no
 * `crypto.subtle` (it needs a secure context) or the file can't be read. The server
 * hashes the same bytes, so this equals a saved run's `paper_sha256`.
 */
export async function sha256Hex(file: Pick<Blob, "arrayBuffer">): Promise<string | null> {
  try {
    const subtle = globalThis.crypto?.subtle;
    if (!subtle) return null;
    const digest = await subtle.digest("SHA-256", await file.arrayBuffer());
    return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
  } catch {
    return null;
  }
}

function completedAt(run: SavedPaper): number {
  const time = Date.parse(run.completed_at || run.started_at || "");
  return Number.isNaN(time) ? 0 : time;
}

/**
 * The saved run to offer for a PDF with this hash: a complete summary beats a partial
 * one, then the newest. Null when the hash is unknown or no run in the library has it.
 */
export function findLibraryMatch(library: SavedPaper[], sha256: string | null): SavedPaper | null {
  if (!sha256) return null;
  const wanted = sha256.toLowerCase();
  const matches = library.filter((run) => run.paper_sha256?.toLowerCase() === wanted);
  if (matches.length === 0) return null;
  const rank = (run: SavedPaper) => (run.research_complete === false ? 0 : 1);
  return [...matches].sort((a, b) => rank(b) - rank(a) || completedAt(b) - completedAt(a))[0];
}

/** "15 October 2026" in the viewer's locale, or "" for a missing or invalid date. */
export function formatRunDate(run: Pick<SavedPaper, "completed_at" | "started_at">): string {
  const time = Date.parse(run.completed_at || run.started_at || "");
  if (Number.isNaN(time)) return "";
  return new Date(time).toLocaleDateString(undefined, { year: "numeric", month: "long", day: "numeric" });
}
