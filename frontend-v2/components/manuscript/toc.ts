// The manuscript's table of contents, from the headings PaperMarkdown reports. Pure, so
// the tree rules and the "which section am I in" rule are unit-tested.

import type { HeadingEntry } from "@/lib/markdown-headings";

export interface TocItem {
  id: string;
  text: string;
  /** The heading level, 1 to 3. */
  level: number;
  /** Indent steps: how many enclosing headings it sits under (0 = top level). */
  depth: number;
}

const MIN_LEVEL = 1;
const MAX_LEVEL = 3;

/**
 * Levels 1 to 3, in document order. A heading is indented once per enclosing heading, so a
 * lone title above the sections nests them, while a skipped level (## then ####) doesn't
 * leave a gap. Headings without text are left out.
 */
export function buildToc(headings: readonly HeadingEntry[]): TocItem[] {
  const open: number[] = []; // levels of the headings the next one sits under
  const items: TocItem[] = [];
  for (const heading of headings) {
    if (heading.level < MIN_LEVEL || heading.level > MAX_LEVEL) continue;
    const text = heading.text.replace(/\s+/g, " ").trim();
    if (!text) continue;
    while (open.length && open[open.length - 1] >= heading.level) open.pop();
    items.push({ id: heading.id, text, level: heading.level, depth: open.length });
    open.push(heading.level);
  }
  return items;
}

/**
 * The section being read: the last heading whose top has reached `offset` (px from the top
 * of the viewport), or the first heading while none has. `tops` are the headings' viewport
 * tops in the same order as `ids`; a heading missing from the page passes Infinity.
 * `atBottom`: the page is scrolled to its end, where the last headings can never reach the
 * offset, so the last heading counts as read.
 */
export function pickActiveId(
  ids: readonly string[],
  tops: readonly number[],
  offset: number,
  atBottom = false,
): string | null {
  if (atBottom && ids.length) return ids[ids.length - 1];
  let active: string | null = ids.length ? ids[0] : null;
  for (let i = 0; i < ids.length; i++) {
    if (tops[i] <= offset) active = ids[i];
    else if (Number.isFinite(tops[i])) break; // headings are in document order
  }
  return active;
}
