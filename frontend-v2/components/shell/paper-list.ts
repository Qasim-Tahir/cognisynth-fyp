// Pure helpers for the paper switcher: how a saved run is named and found.

import type { SavedPaper } from "@/lib/api";

/** What the switcher shows for a run: its title, else the PDF's file name, else the run id. */
export function paperName(paper: Pick<SavedPaper, "title" | "original_filename" | "run_id">): string {
  return paper.title?.trim() || paper.original_filename?.trim() || paper.run_id;
}

/** Keeps the runs whose title, file name or run id contains every word of `query`. */
export function filterPapers(papers: SavedPaper[], query: string): SavedPaper[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (words.length === 0) return papers;
  return papers.filter((paper) => {
    const haystack = `${paper.title ?? ""} ${paper.original_filename ?? ""} ${paper.run_id}`.toLowerCase();
    return words.every((word) => haystack.includes(word));
  });
}

/** "14 Oct 2026", or "" when the timestamp is missing or not a date. */
export function formatDate(iso: string | null | undefined): string {
  if (!iso) return "";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
}
