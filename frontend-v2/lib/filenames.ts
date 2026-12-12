// Download file names. They come from the paper's identity (title, then stem, then the
// uploaded file name), never from the summary's "Paper Summary" heading.

import type { SavedPaper } from "./api";

const MAX_SLUG = 60;

export function slugify(text: string): string {
  return text
    .normalize("NFKD")
    .replace(/[̀-ͯ]/g, "")
    .toLowerCase()
    .replace(/\.pdf$/i, "")
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, MAX_SLUG)
    .replace(/_+$/g, "");
}

export function paperSlug(paper: Pick<SavedPaper, "title" | "stem" | "original_filename"> | null | undefined): string {
  for (const candidate of [paper?.title, paper?.stem, paper?.original_filename]) {
    const slug = candidate ? slugify(candidate) : "";
    if (slug) return slug;
  }
  return "paper";
}

/** `paperFilename(paper, "summary", "pdf")` → `deepseek_ocr_summary.pdf`. */
export function paperFilename(
  paper: Pick<SavedPaper, "title" | "stem" | "original_filename"> | null | undefined,
  what: string,
  extension: string,
): string {
  return `${paperSlug(paper)}_${slugify(what) || "export"}.${extension.replace(/^\./, "")}`;
}
