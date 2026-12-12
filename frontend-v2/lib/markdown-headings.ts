// Heading ids for PaperMarkdown, assigned on the parsed markdown tree (mdast) by a small
// remark plugin, so every heading react-markdown renders (ATX, setext, inside lists) gets
// one unique id, and the same list feeds the table of contents.

import { slugify } from "./markdown-prep";

export interface HeadingEntry {
  level: number;
  text: string;
  id: string;
  /** 1-based source line in the prepared markdown. */
  line: number;
}

/** The part of an mdast node this file reads (structural, so no mdast types are imported). */
export interface MdNode {
  type: string;
  depth?: number;
  value?: string;
  children?: MdNode[];
  position?: { start: { line: number } };
  data?: { hProperties?: Record<string, unknown> } & Record<string, unknown>;
}

/** Plain text of a node: text, inline code and inline math values, in order. */
export function nodeText(node: MdNode): string {
  if (typeof node.value === "string" && node.type !== "html") return node.value;
  return (node.children ?? []).map(nodeText).join("");
}

/** `base`, then `base-2`, `base-3`, … skipping ids already used (also a literal "Results 2"). */
export function uniqueId(base: string, used: Set<string>): string {
  let id = base;
  for (let n = 2; used.has(id); n++) id = `${base}-${n}`;
  used.add(id);
  return id;
}

/** Sets `data.hProperties.id` on every heading in document order and returns the list. */
export function assignHeadingIds(tree: MdNode): HeadingEntry[] {
  const used = new Set<string>();
  const headings: HeadingEntry[] = [];
  const walk = (node: MdNode) => {
    if (node.type === "heading") {
      const text = nodeText(node).trim();
      const id = uniqueId(slugify(text), used);
      node.data = { ...node.data, hProperties: { ...node.data?.hProperties, id } };
      headings.push({ level: node.depth ?? 1, text, id, line: node.position?.start.line ?? 0 });
    }
    node.children?.forEach(walk);
  };
  walk(tree);
  return headings;
}

/** Where the plugin leaves the headings of the last run. */
export interface HeadingSink {
  headings: HeadingEntry[];
}

/** remark plugin: `remarkPlugins={[[remarkHeadingIds, sink]]}`. */
export function remarkHeadingIds(sink: HeadingSink) {
  return (tree: MdNode) => {
    sink.headings = assignHeadingIds(tree);
  };
}
