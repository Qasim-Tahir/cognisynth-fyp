// The Figures page's data: GET /api/figures → {images: [{url, tag, label, pages, picture_index}]},
// read defensively, ordered and numbered by Docling's picture index (never by position after
// filtering), plus the small pure helpers the gallery and its lightbox use.

export interface FigureItem {
  /** Server-relative image URL; it already carries the run identity (/api/run-image/…?runId=…). */
  url: string;
  tag: string;
  /** The vision model's description. */
  label: string;
  pages: number[];
  /** Docling picture index: the `N` of `/figures#picture-N` and of the manuscript's placeholder. */
  pictureIndex: number | null;
}

/** Descriptions longer than this are clamped to a few lines with a "Show more" toggle. */
export const LONG_DESCRIPTION_CHARS = 180;

function parseFigure(raw: unknown): FigureItem | null {
  if (!raw || typeof raw !== "object") return null;
  const f = raw as Record<string, unknown>;
  if (typeof f.url !== "string" || !f.url) return null;
  const tag = typeof f.tag === "string" ? f.tag : "";
  if (tag === "OTHER") return null; // logos, banners and page furniture
  const index = f.picture_index;
  return {
    url: f.url,
    tag: tag || "FIGURE",
    label: typeof f.label === "string" ? f.label.trim() : "",
    pages: Array.isArray(f.pages) ? f.pages.filter((p): p is number => typeof p === "number") : [],
    pictureIndex: typeof index === "number" && Number.isInteger(index) && index >= 0 ? index : null,
  };
}

/** Figures in picture-index order; those without an index keep their order, after the rest. */
export function sortFigures(figures: FigureItem[]): FigureItem[] {
  return figures
    .map((figure, position) => ({ figure, position }))
    .sort((a, b) => {
      const x = a.figure.pictureIndex;
      const y = b.figure.pictureIndex;
      if (x !== null && y !== null && x !== y) return x - y;
      if (x !== null && y === null) return -1;
      if (x === null && y !== null) return 1;
      return a.position - b.position;
    })
    .map((entry) => entry.figure);
}

/** The figures of a `/api/figures` answer, or null when it isn't one. */
export function parseFigures(data: unknown): FigureItem[] | null {
  if (!data || typeof data !== "object") return null;
  const images = (data as Record<string, unknown>).images;
  if (!Array.isArray(images)) return null;
  return sortFigures(images.map(parseFigure).filter((f): f is FigureItem => f !== null));
}

/** The element id of a figure's card, matching `figureHref` in lib/nav.ts. */
export function figureAnchor(pictureIndex: number): string {
  return `picture-${pictureIndex}`;
}

/** The picture index a URL hash points at (`#picture-9` → 9), or null. */
export function indexFromHash(hash: string): number | null {
  const match = /^#picture-(\d+)$/.exec(hash);
  return match ? Number(match[1]) : null;
}

/** The next position in a ring of `length` items; -1 steps back. */
export function stepIndex(position: number, delta: 1 | -1, length: number): number {
  if (length <= 0) return 0;
  return (((position + delta) % length) + length) % length;
}

export function isLongDescription(text: string): boolean {
  return text.length > LONG_DESCRIPTION_CHARS;
}

/** "p. 13" / "pp. 4, 5" / "". */
export function pagesLabel(pages: number[]): string {
  if (pages.length === 0) return "";
  return pages.length === 1 ? `p. ${pages[0]}` : `pp. ${pages.join(", ")}`;
}

/** The figure's heading: "Picture 9", or just "Figure" when the server sent no index. */
export function figureTitle(figure: FigureItem): string {
  return figure.pictureIndex === null ? "Figure" : `Picture ${figure.pictureIndex}`;
}
