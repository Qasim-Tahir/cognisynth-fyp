// Pure text passes that turn the pipeline's markdown into what PaperMarkdown renders.
// Special content becomes ordinary markdown the renderer recognises:
//   ⚠[unverified]                       → [unverified](#unverified)   (amber badge)
//   [Ref: chunk_00012]                  → [1](#cite-chunk_00012)       (citation chip)
//   [TAG]\ndescription\n<!-- image -->  → a ~~~~figure fence with JSON (figure placeholder)
// so react-markdown keeps parsing everything else (tables, lists, math) normally.

export type MarkdownVariant = "summary" | "manuscript" | "chat";

export const UNVERIFIED_HREF = "#unverified";
export const CITE_HREF = "#cite-";
export const FIGURE_LANG = "figure";

/** What the old InlineText showed on hover; summarize_v2 writes the mark (doc_utils.UNVERIFIED_MARK). */
export const UNVERIFIED_TOOLTIP =
  "This number, or the comparison it is part of, could not be verified against the paper's text or table rows, even after a rewrite. Check it in the paper.";

export function normalizeNewlines(text: string): string {
  return text.replace(/\r\n?/g, "\n");
}

/**
 * Display math as remark-math reads it: a `$$` line, the formula, a `$$` line.
 * - `$$$$…$$$$` and `$$$…$$$` lines (richy_v2 sometimes wrapped a delimited formula again);
 * - one-line `$$…$$` (common in chat answers).
 * Only whole lines are rewritten, so dollar amounts inside prose are left alone.
 */
export function collapseMathDelimiters(text: string): string {
  return text
    .replace(/^[ \t]*\${3,4}([^\n]+?)\${3,4}[ \t]*$/gm, (_, body: string) => `\n$$\n${body.trim()}\n$$\n`)
    .replace(/^[ \t]*\$\$([^\n$][^\n]*?)\$\$[ \t]*$/gm, (_, body: string) => `\n$$\n${body.trim()}\n$$\n`);
}

// Section titles Docling sometimes leaves as plain lines.
const KNOWN_SECTIONS = [
  "Abstract",
  "Introduction",
  "Related Works?",
  "Background",
  "Preliminaries",
  "Methodology",
  "Methods?",
  "Approach",
  "Experiments?",
  "Experimental Setup",
  "Evaluation",
  "Results?",
  "Discussion",
  "Conclusions?",
  "Limitations",
  "Acknowledge?ments?",
  "References",
  "Appendix",
  "Bibliography",
].join("|");

// Without a number only unambiguous titles count: "Result", "Method", "Evaluation" also
// appear alone as figure panel labels (deepseek.md has two bare "Result" lines).
const BARE_SECTIONS = new Set([
  "abstract",
  "introduction",
  "related work",
  "related works",
  "background",
  "preliminaries",
  "methodology",
  "experimental setup",
  "discussion",
  "limitations",
  "conclusion",
  "conclusions",
  "acknowledgment",
  "acknowledgments",
  "acknowledgement",
  "acknowledgements",
  "references",
  "appendix",
  "bibliography",
]);

// "1 Introduction", "2.3 Related Work", "A Appendix", or a bare "Conclusion" on its own line.
// "1. Introduction" is left alone: markdown reads it as an ordered list item.
const SECTION_LINE = new RegExp(
  `^[ \\t]*((?:\\d+(?:\\.\\d+)+|\\d+|[A-Z])[ \\t]+)?((?:${KNOWN_SECTIONS})\\b[^\\n]{0,60}?)[ \\t]*$`,
);

/**
 * Tracks ``` / ~~~ fences and `$$` display-math lines, so passes can skip their content.
 * `$$` toggles only on a line of its own (collapseMathDelimiters puts it there).
 */
function fenceTracker() {
  let open: string | null = null;
  return (line: string): boolean => {
    const marker = /^\s*(`{3,}|~{3,})/.exec(line)?.[1] ?? (/^\s*\$\$\s*$/.test(line) ? "$$" : null);
    if (marker) {
      const kind = marker[0];
      if (open === null) open = kind;
      else if (open === kind) open = null;
      return true;
    }
    return open !== null;
  };
}

/** Promotes plain section lines to `##` headings. Only lines with a blank line before and after count. */
export function promoteSectionHeadings(text: string): string {
  const lines = text.split("\n");
  const inFence = fenceTracker();
  return lines
    .map((line, i) => {
      if (inFence(line)) return line;
      const before = i === 0 ? "" : lines[i - 1];
      const after = i === lines.length - 1 ? "" : lines[i + 1];
      if (before.trim() || after.trim()) return line;
      const match = SECTION_LINE.exec(line);
      if (!match) return line;
      const number = (match[1] ?? "").trim();
      const title = match[2].trim();
      // A one-line paragraph ("Results are shown below.") is not a title.
      if (/[.!?:;,]$/.test(title)) return line;
      if (!number && !BARE_SECTIONS.has(title.toLowerCase())) return line;
      return `## ${number ? `${number} ` : ""}${title}`;
    })
    .join("\n");
}

// Evidence markers the summary model sometimes leaves in the text ([E3], [​E2], (E1), 【E1】).
const SPACE = "[\\s\\u200b\\u00a0\\u202f]";
// Leading space only (not newlines), so a marker that starts a paragraph doesn't merge it
// into the previous one.
const LEFTOVER_MARKERS = new RegExp(
  `[ \\t\\u200b\\u00a0\\u202f]*(?:\\[${SPACE}*[EG]\\d+(?:${SPACE}*[,;]${SPACE}*[EG]?\\d+)*${SPACE}*\\]` +
    `|\\([\\s\\u200b]*[EG]\\d+(?:\\s*[,;]\\s*[EG]\\d+)*[\\s\\u200b]*\\)|【[^】]*】)`,
  "g",
);

export function stripEvidenceMarkers(text: string): string {
  return text.replace(LEFTOVER_MARKERS, "");
}

/** `⚠[unverified]` → a link the renderer turns into the amber badge. */
export function markUnverified(text: string): string {
  return text.replace(/[ \t]?⚠\[unverified\]/g, ` [unverified](${UNVERIFIED_HREF})`);
}

/**
 * `[Ref: chunk_00012]` (qa_engine_v2's format) → `[1](#cite-chunk_00012)`, numbered by first
 * appearance, so the renderer shows each one as a citation chip.
 */
export function linkifyCitations(text: string): string {
  const numbers = new Map<string, number>();
  return text.replace(/\s*\[Ref:\s*(chunk_\d+)\]/g, (_, id: string) => {
    if (!numbers.has(id)) numbers.set(id, numbers.size + 1);
    return ` [${numbers.get(id)}](${CITE_HREF}${id})`;
  });
}

/** The figure types richy_v2 writes above a picture (richy_v2.FIGURE_TYPES, plus OTHER). */
export const FIGURE_TAGS = [
  "RESULT_CHART",
  "ARCHITECTURE_DIAGRAM",
  "EXAMPLE_OUTPUT",
  "METHODOLOGY_FIGURE",
  "DATASET_SAMPLE",
  "OTHER",
] as const;

const FIGURE_TAG_LINE = new RegExp(`(?:^|\\n)\\[(${FIGURE_TAGS.join("|")})\\]\\n`, "g");

/** The last `[TAG]` line of a known figure type in `chunk`: where it starts and where its description begins. */
function lastFigureTag(chunk: string): { tag: string; start: number; end: number } | null {
  let last: RegExpExecArray | null = null;
  for (const match of chunk.matchAll(FIGURE_TAG_LINE)) last = match;
  if (!last) return null;
  return { tag: last[1], start: last.index, end: last.index + last[0].length };
}

export interface FigureToken {
  /** Docling picture index: the n-th `<!-- image -->` in the manuscript (0-based). */
  index: number;
  tag: string;
  description: string;
}

/**
 * Replaces each `<!-- image -->` (with the `[TAG]` description block richy_v2 writes above it)
 * by a figure fence. The n-th marker is Docling picture n, the `picture_index` that
 * GET /api/figures returns. Decorative `[OTHER]` pictures are dropped but still counted.
 * `[KV: …]` lines are machine-readable values for the graph and are removed.
 */
export function figureBlocks(text: string): string {
  const parts = text.split(/<!--\s*image\s*-->/);
  let out = "";
  parts.forEach((part, index) => {
    if (index === parts.length - 1) {
      out += part;
      return;
    }
    let chunk = part;
    let tag = "FIGURE";
    let description = "";
    const block = lastFigureTag(chunk);
    if (block) {
      tag = block.tag;
      description = chunk
        .slice(block.end)
        .split("\n")
        .filter((line) => !/^\s*\[KV:/.test(line))
        .join("\n")
        .trim();
      chunk = chunk.slice(0, block.start);
    }
    out += chunk;
    if (tag !== "OTHER") {
      const token: FigureToken = { index, tag, description };
      out += `\n\n~~~~${FIGURE_LANG}\n${JSON.stringify(token)}\n~~~~\n\n`;
    }
  });
  return out.replace(/^[ \t]*\[KV:[^\n]*$/gm, "");
}

export function parseFigureToken(raw: string): FigureToken | null {
  try {
    const value = JSON.parse(raw) as Partial<FigureToken>;
    if (typeof value.index !== "number" || typeof value.tag !== "string") return null;
    return { index: value.index, tag: value.tag, description: typeof value.description === "string" ? value.description : "" };
  } catch {
    return null;
  }
}

/** `RESULT_CHART` → `Result chart`. */
export function figureLabel(tag: string): string {
  const words = tag.toLowerCase().replace(/_/g, " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}

/**
 * `<eos>`, `<think>`, `List<int>`: angle-bracket tokens papers and answers mention would be
 * read as inline HTML and dropped (the renderer skips HTML). Escape them outside code and math.
 */
export function escapeHtmlLike(text: string): string {
  const inFence = fenceTracker();
  return text
    .split("\n")
    .map((line) => {
      if (inFence(line)) return line;
      // Odd parts are inline code spans: leave them as written.
      return line
        .split(/(`+[^`]*`+)/)
        .map((part, i) => (i % 2 === 1 ? part : part.replace(/<(?=[A-Za-z/!?])/g, "&lt;")))
        .join("");
    })
    .join("\n");
}

/** Three or more newlines → one blank line. */
export function collapseBlankLines(text: string): string {
  return text.replace(/\n{3,}/g, "\n\n");
}

/** The full pass for one variant. */
export function prepareMarkdown(markdown: string, variant: MarkdownVariant): string {
  let text = collapseMathDelimiters(normalizeNewlines(markdown));
  if (variant === "manuscript") {
    text = promoteSectionHeadings(figureBlocks(text));
  } else {
    text = stripEvidenceMarkers(text);
    if (variant === "chat") text = linkifyCitations(text);
  }
  text = escapeHtmlLike(markUnverified(text));
  return collapseBlankLines(text).trim();
}

// ── Headings ─────────────────────────────────────────────────────────────────
// Ids are assigned on the parsed tree (lib/markdown-headings.ts), so setext headings and
// headings inside lists get them too.
export function slugify(text: string): string {
  return (
    text
      .normalize("NFKD")
      .replace(/[\u0300-\u036f]/g, "")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "") || "section"
  );
}

// ── Links ────────────────────────────────────────────────────────────────────
export type LinkKind = "citation" | "unverified" | "external" | "internal" | "text";

/** What an href in paper text may become. Anything not http(s) or in-app renders as plain text. */
export function classifyHref(href: string | undefined | null): LinkKind {
  if (!href) return "text";
  if (href === UNVERIFIED_HREF) return "unverified";
  if (href.startsWith(CITE_HREF)) return /^chunk_\d{1,6}$/.test(href.slice(CITE_HREF.length)) ? "citation" : "text";
  if (/^https?:\/\/\S+$/i.test(href)) return "external";
  // "/\\host" and "/%5chost" are treated as "//host" by browsers: not internal.
  if (/^(\/(?![/\\])|#)[^\s\\]*$/.test(href) && !/%5c/i.test(href)) return "internal";
  return "text";
}
