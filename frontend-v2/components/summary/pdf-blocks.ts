// The summary markdown as a flat list of blocks for the PDF, in the order the page shows
// them. Pure (no react-pdf import), so it is unit-tested and the heavy PDF library stays
// out of the page bundle: only summary-pdf.tsx, loaded on click, turns blocks into a PDF.
//
// The same passes as the page run first (evidence markers removed, `$$` math on its own
// lines). Then the text is read line by line: ATX and setext headings, rules, bullet and
// numbered lists (numbers as the page counts them), block quotes, fenced code and `$$`
// formulas (as monospace blocks), GFM tables, and paragraphs with hard line breaks.
// Text is made safe for the PDF's built-in Helvetica (WinAnsi): see `pdfSafeText`.

import { collapseMathDelimiters, normalizeNewlines, stripEvidenceMarkers } from "@/lib/markdown-prep";

export interface PdfRun {
  text: string;
  bold?: boolean;
  italic?: boolean;
  code?: boolean;
}

export type PdfBlock =
  | { type: "heading"; level: 1 | 2 | 3 | 4; runs: PdfRun[] }
  | { type: "paragraph"; runs: PdfRun[] }
  | { type: "list-item"; marker: string; depth: number; runs: PdfRun[] }
  | { type: "quote"; runs: PdfRun[] }
  | { type: "code"; text: string }
  | { type: "table"; header: PdfRun[][]; rows: PdfRun[][][] }
  | { type: "rule" };

// ── Text that Helvetica can draw ─────────────────────────────────────────────
// The built-in fonts cover WinAnsi (Latin-1 plus a few punctuation marks). Anything else is
// either spelled out ("alpha", "<=") or becomes "?", never a blank or wrong glyph.
const REPLACEMENTS: Record<string, string> = {
  "‐": "-", // hyphen
  "‑": "-", // non-breaking hyphen (the summary model writes "high‑compression")
  "‒": "-",
  "―": "—",
  "−": "-", // minus sign
  "≈": "~",
  "∼": "~",
  "≃": "~",
  "≤": "<=",
  "≥": ">=",
  "≠": "!=",
  "→": "->",
  "←": "<-",
  "↔": "<->",
  "⇒": "=>",
  "∞": "inf",
  "∗": "*",
  "⋅": "·",
  "∙": "·",
  "√": "sqrt",
  "ﬁ": "fi",
  "ﬂ": "fl",
  "ﬀ": "ff",
  "ﬃ": "ffi",
  "ﬄ": "ffl",
  "α": "alpha",
  "β": "beta",
  "γ": "gamma",
  "δ": "delta",
  "ε": "epsilon",
  "θ": "theta",
  "λ": "lambda",
  "μ": "µ",
  "π": "pi",
  "ρ": "rho",
  "σ": "sigma",
  "τ": "tau",
  "φ": "phi",
  "ω": "omega",
  "Δ": "Delta",
  "Σ": "Sigma",
  "Ω": "Omega",
  "ζ": "zeta",
  "η": "eta",
  "ι": "iota",
  "κ": "kappa",
  "ν": "nu",
  "ξ": "xi",
  "υ": "upsilon",
  "χ": "chi",
  "ψ": "psi",
  "Γ": "Gamma",
  "Θ": "Theta",
  "Λ": "Lambda",
  "Π": "Pi",
  "Φ": "Phi",
  "Ψ": "Psi",
  "∈": "in",
  "∑": "sum",
  "∏": "prod",
  "∂": "d",
  "∇": "nabla",
  "∝": "~",
  "′": "'",
  "″": '"',
  "ℓ": "l",
};

// Beyond U+00FF, WinAnsi also has these (€ ‚ ƒ „ … † ‡ ˆ ‰ Š ‹ Œ Ž ‘ ’ “ ” • – — ˜ ™ š › œ ž Ÿ).
const WIN_ANSI_EXTRA = new Set("\u20AC\u201A\u0192\u201E\u2026\u2020\u2021\u02C6\u2030\u0160\u2039\u0152\u017D\u2018\u2019\u201C\u201D\u2022\u2013\u2014\u02DC\u2122\u0161\u203A\u0153\u017E\u0178");

// Superscripts and subscripts (U+2070-U+209F and Latin-1 ¹²³) are not in Helvetica: "10¹⁹" →
// "10^19", "d⁻⁰·⁵" → "d^-0.5" (a middle dot between superscript digits is a decimal point),
// "β₁" → "beta1". Unicode's compatibility decomposition gives the plain character.
const SUPERSCRIPT_RUN = /[\u2070\u2071\u00B9\u00B2\u00B3\u2074-\u207F]+(?:\u00B7[\u2070\u00B9\u00B2\u00B3\u2074-\u2079]+)*/gu;
const SUBSCRIPT_RUN = /[\u2080-\u209C\u1D62\u2C7C]+/gu;
const plainDigits = (run: string) => run.normalize("NFKD").replace(/\u2212/g, "-");

/** `⚠[unverified]` → ` [unverified]` (the warning sign is not in Helvetica; the word stays). */
export function pdfSafeText(text: string): string {
  const cleaned = text
    .replace(/[ \t]?\u26A0\uFE0F?[ \t]?\[unverified\]/g, " [unverified]")
    .replace(/\u26A0\uFE0F?[ \t]?/g, "")
    .replace(/[\u200B-\u200D\u2060\uFEFF\u00AD]/g, "")
    .replace(/[\u00A0\u2002-\u200A\u202F\u205F]/g, " ")
    .replace(SUPERSCRIPT_RUN, (run) => `^${plainDigits(run).replace(/\u00B7/g, ".")}`)
    .replace(SUBSCRIPT_RUN, plainDigits);
  let out = "";
  for (const char of cleaned) {
    const replacement = REPLACEMENTS[char];
    if (replacement !== undefined) out += replacement;
    else if (char === "\n" || char === "\t" || char.charCodeAt(0) <= 0xff || WIN_ANSI_EXTRA.has(char)) out += char;
    else out += "?";
  }
  return out;
}

// ── Inline text ──────────────────────────────────────────────────────────────
// `\*` must not open emphasis: park escaped markers on private-use characters until the end.
const PARKED: Record<string, string> = { "*": String.fromCharCode(0xe000), _: String.fromCharCode(0xe001), "`": String.fromCharCode(0xe002) };
const unpark = (text: string) => text.replace(/[\uE000-\uE002]/g, (c) => Object.keys(PARKED).find((k) => PARKED[k] === c) ?? c);

const NAMED_ENTITIES: Record<string, string> = { amp: "&", lt: "<", gt: ">", quot: '"', apos: "'", nbsp: " " };

/** The character references the page decodes (&amp; &lt; &gt; &quot; &#39; &#x27; …), once. */
export function decodeEntities(text: string): string {
  return text.replace(/&(?:#(\d{1,7})|#[xX]([0-9a-fA-F]{1,6})|([a-zA-Z]+));/g, (whole, dec?: string, hex?: string, name?: string) => {
    if (name) return NAMED_ENTITIES[name] ?? whole;
    const code = dec ? Number.parseInt(dec, 10) : Number.parseInt(hex as string, 16);
    return code > 0 && code <= 0x10ffff ? String.fromCodePoint(code) : whole;
  });
}

function plainInline(text: string): string {
  return text
    .replace(/\\([*_`])/g, (_, c: string) => PARKED[c])
    .replace(/!\[([^\]]*)\]\([^)]*\)/g, (_, alt: string) => `[${alt || "image"}]`) // images never load
    .replace(/\[([^\]]+)\]\((?:[^()\s]|\([^)]*\))*\)/g, "$1") // links keep their text
    .replace(/\\([\\`*_{}[\]()#+\-.!|$])/g, "$1");
}

type Style = Omit<PdfRun, "text">;

// Emphasis as CommonMark reads it, simplified: `_` only opens after a non-word character and
// closes before one (so d_model and snake_case stay as written); `*` may sit inside a word.
const WORD = "[\\p{L}\\p{N}_]";
const SPANS: Array<{ re: RegExp; style: Style }> = [
  { re: /`([^`\n]+)`/gu, style: { code: true } },
  { re: /\*\*\*(?=\S)([\s\S]+?)(?<=\S)\*\*\*/gu, style: { bold: true, italic: true } },
  { re: /\*\*(?=\S)([\s\S]+?)(?<=\S)\*\*(?!\*)/gu, style: { bold: true } },
  { re: new RegExp(`(?<!${WORD})__(?=\\S)([\\s\\S]+?)(?<=\\S)__(?!${WORD})`, "gu"), style: { bold: true } },
  { re: /\*(?=[^\s*])([\s\S]+?)(?<=[^\s*])\*(?!\*)/gu, style: { italic: true } },
  { re: new RegExp(`(?<!${WORD})_(?=[^\\s_])([\\s\\S]+?)(?<=[^\\s_])_(?!${WORD})`, "gu"), style: { italic: true } },
];

/** Bold, italic (also nested and combined) and code spans as runs; links, images, escapes and entities as text. */
export function inlineRuns(text: string): PdfRun[] {
  const runs: PdfRun[] = [];
  const push = (value: string, style: Style) => {
    const safe = pdfSafeText(unpark(style.code ? value : decodeEntities(value)));
    if (!safe) return;
    const last = runs[runs.length - 1];
    if (last && !last.bold === !style.bold && !last.italic === !style.italic && !last.code === !style.code) last.text += safe;
    else runs.push({ text: safe, ...style });
  };
  const walk = (source: string, inherited: Style) => {
    let at = 0;
    while (at < source.length) {
      // The earliest opening wins; at the same place, the longer delimiter (listed first).
      let best: { index: number; end: number; inner: string; style: Style } | null = null;
      for (const { re, style } of SPANS) {
        re.lastIndex = at;
        const match = re.exec(source);
        if (match && (!best || match.index < best.index)) {
          best = { index: match.index, end: match.index + match[0].length, inner: match[1], style };
        }
      }
      if (!best) break;
      push(source.slice(at, best.index), inherited);
      const style: Style = {
        ...inherited,
        ...best.style,
        bold: inherited.bold || best.style.bold,
        italic: inherited.italic || best.style.italic,
      };
      if (best.style.code) push(best.inner, style);
      else walk(best.inner, style);
      at = best.end;
    }
    push(source.slice(at), inherited);
  };
  // Links are reduced first, so `[**bold**](x)` still reads as bold.
  walk(plainInline(text), {});
  return runs;
}

// ── Blocks ───────────────────────────────────────────────────────────────────
const ATX = /^ {0,3}(#{1,6})[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$/;
const RULE = /^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$/;
const SETEXT = /^ {0,3}(=+|-+)[ \t]*$/;
const LIST_ITEM = /^([ \t]*)([-*+]|\d{1,9}[.)])[ \t]+(.*)$/;
const FENCE = /^ {0,3}(`{3,}|~{3,})/;
const TABLE_DELIMITER = /^[ \t]*\|?[ \t]*:?-+:?[ \t]*(?:\|[ \t]*:?-+:?[ \t]*)*\|?[ \t]*$/;

function splitRow(line: string): string[] {
  let row = line.trim();
  if (row.startsWith("|")) row = row.slice(1);
  if (row.endsWith("|") && !row.endsWith("\\|")) row = row.slice(0, -1);
  return row.split(/(?<!\\)\|/).map((cell) => cell.trim().replace(/\\\|/g, "|"));
}

/** The row with exactly `width` cells: short rows are padded, extra cells dropped (as the page's table does). */
function fitRow(cells: string[], width: number): string[] {
  return Array.from({ length: width }, (_, i) => cells[i] ?? "");
}

const headingLevel = (depth: number): 1 | 2 | 3 | 4 => Math.min(depth, 4) as 1 | 2 | 3 | 4;

/** Joins paragraph lines; a line ending in two spaces (or a backslash) keeps its line break. */
function joinLines(lines: string[]): string {
  return lines.reduce((text, line, i) => {
    if (i === 0) return line.trim();
    const previous = lines[i - 1];
    const hardBreak = / {2,}$/.test(previous) || /\\$/.test(previous);
    return `${text.replace(/\\$/, "")}${hardBreak ? "\n" : " "}${line.trim()}`;
  }, "").trim();
}

export function summaryToPdfBlocks(markdown: string): PdfBlock[] {
  const lines = collapseMathDelimiters(stripEvidenceMarkers(normalizeNewlines(markdown))).split("\n");
  const blocks: PdfBlock[] = [];

  let paragraph: string[] = [];
  const flushParagraph = () => {
    if (paragraph.length) blocks.push({ type: "paragraph", runs: inlineRuns(joinLines(paragraph)) });
    paragraph = [];
  };

  // Lists: the indent stack gives each item its depth; `counters[depth]` the number the page shows.
  let indents: number[] = [];
  let counters: Array<number | null> = [];
  let lastItem: Extract<PdfBlock, { type: "list-item" }> | null = null;
  let lastItemText = "";
  const endList = () => {
    indents = [];
    counters = [];
    lastItem = null;
  };
  const setItemText = (text: string) => {
    if (lastItem) lastItem.runs = inlineRuns(text);
  };

  // A blank line does not end a list: items around it are one (loose) list, as the page reads
  // them. The next line decides: another item, an indented paragraph of the last item, or
  // anything else, which ends the list.
  let afterBlank = false;

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];

    if (!line.trim()) {
      flushParagraph();
      afterBlank = true;
      continue;
    }
    const followsBlank = afterBlank;
    afterBlank = false;

    // Block starts other than an item or an indented continuation end the list first.
    const startsItem = LIST_ITEM.test(line) && !RULE.test(line);
    const continuesItem = lastItem !== null && !paragraph.length && !startsItem && (!followsBlank || /^(?: {2,}|\t)/.test(line));
    if (!startsItem && !continuesItem) endList();

    const fence = FENCE.exec(line) ?? (/^\s*\$\$\s*$/.test(line) ? ["$$", "$$"] : null);
    if (fence) {
      flushParagraph();
      endList();
      const marker = fence[1];
      const body: string[] = [];
      for (i++; i < lines.length; i++) {
        const closes = marker === "$$" ? /^\s*\$\$\s*$/.test(lines[i]) : lines[i].trim().startsWith(marker);
        if (closes) break;
        body.push(lines[i]);
      }
      blocks.push({ type: "code", text: pdfSafeText(body.join("\n")) });
      continue;
    }

    const atx = ATX.exec(line);
    if (atx) {
      flushParagraph();
      endList();
      blocks.push({ type: "heading", level: headingLevel(atx[1].length), runs: inlineRuns(atx[2]) });
      continue;
    }

    const underline = paragraph.length ? SETEXT.exec(line) : null;
    if (underline) {
      const level = underline[1].startsWith("=") ? 1 : 2;
      blocks.push({ type: "heading", level, runs: inlineRuns(joinLines(paragraph)) });
      paragraph = [];
      continue;
    }

    if (RULE.test(line)) {
      flushParagraph();
      endList();
      blocks.push({ type: "rule" });
      continue;
    }

    if (line.includes("|") && TABLE_DELIMITER.test(lines[i + 1] ?? "") && (lines[i + 1] ?? "").includes("-")) {
      flushParagraph();
      endList();
      const header = splitRow(line).map(inlineRuns);
      const rows: PdfRun[][][] = [];
      for (i += 2; i < lines.length && lines[i].trim() && lines[i].includes("|"); i++) {
        rows.push(fitRow(splitRow(lines[i]), header.length).map(inlineRuns));
      }
      i--;
      blocks.push({ type: "table", header, rows });
      continue;
    }

    if (/^ {0,3}>/.test(line)) {
      flushParagraph();
      endList();
      const quote: string[] = [];
      for (; i < lines.length && /^ {0,3}>/.test(lines[i]); i++) quote.push(lines[i].replace(/^ {0,3}> ?/, ""));
      i--;
      blocks.push({ type: "quote", runs: inlineRuns(joinLines(quote)) });
      continue;
    }

    const item = LIST_ITEM.exec(line);
    if (item) {
      flushParagraph();
      const indent = item[1].replace(/\t/g, "    ").length;
      while (indents.length && indents[indents.length - 1] > indent) {
        indents.pop();
        counters.length = indents.length;
      }
      if (!indents.length || indents[indents.length - 1] < indent) indents.push(indent);
      const depth = indents.length - 1;
      counters.length = depth + 1;
      const ordered = /^\d/.test(item[2]);
      let marker = "•";
      if (ordered) {
        // A list counts up from its first number, whatever the later items say (as the page does).
        const before = counters[depth];
        const next: number = typeof before === "number" ? before + 1 : Number.parseInt(item[2], 10);
        counters[depth] = next;
        marker = `${next}.`;
      } else {
        counters[depth] = null; // a bullet: a numbered item next to it starts a new list
      }
      lastItem = { type: "list-item", marker, depth, runs: [] };
      lastItemText = item[3];
      setItemText(lastItemText);
      blocks.push(lastItem);
      continue;
    }

    // Text after a list item continues it: lazily (no blank line), or as an indented paragraph.
    if (continuesItem) {
      lastItemText = `${lastItemText}${followsBlank ? "\n\n" : " "}${line.trim()}`;
      setItemText(lastItemText);
      continue;
    }
    paragraph.push(line);
  }
  flushParagraph();
  return blocks;
}
