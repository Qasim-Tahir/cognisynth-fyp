"use client";

// The one markdown renderer for summaries, manuscripts and chat answers: GFM tables and
// lists, KaTeX display math, citation chips, the "unverified" badge and figure placeholders.
// The text passes are in lib/markdown-prep.ts and heading ids in lib/markdown-headings.ts
// (both pure, unit-tested); this file only maps the result to elements.
// - Raw HTML is never rendered (`skipHtml`; angle-bracket tokens are escaped as text first).
// - Only `$$` display math: single `$` is prose (summaries quote costs like $0.001).
// - Images load only from in-app paths in a manuscript; model-written text (summary, chat)
//   never loads an image, so an answer can't make the browser fetch an outside URL.
// - The component map is fixed per variant, so a re-render never remounts the document
//   (open citation popovers and expanded figures survive).

import "katex/dist/katex.min.css";

import { createContext, useContext, useEffect, useMemo } from "react";
import Link from "next/link";
import ReactMarkdown, { type Components, type ExtraProps } from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import { ExternalLink, Image as ImageIcon } from "lucide-react";

import { CitationChip } from "@/components/sources/citation-chip";
import { remarkHeadingIds, type HeadingEntry, type HeadingSink } from "@/lib/markdown-headings";
import {
  CITE_HREF,
  FIGURE_LANG,
  UNVERIFIED_TOOLTIP,
  classifyHref,
  figureLabel,
  parseFigureToken,
  prepareMarkdown,
  slugify,
  type MarkdownVariant,
} from "@/lib/markdown-prep";
import { figureHref } from "@/lib/nav";
import { cn } from "@/lib/utils";

export type { HeadingEntry } from "@/lib/markdown-headings";

export interface PaperMarkdownProps {
  markdown: string;
  variant: MarkdownVariant;
  /** Extra content after a heading (the summary puts each field's source chips there). */
  renderHeadingExtra?: (heading: HeadingEntry) => React.ReactNode;
  /** Called with the headings (ids for anchors) whenever the text changes, for a table of contents. */
  onHeadings?: (headings: HeadingEntry[]) => void;
  className?: string;
}

type Element = NonNullable<ExtraProps["node"]>;
type ElementContent = Element["children"][number];
type Plugins = NonNullable<React.ComponentProps<typeof ReactMarkdown>["remarkPlugins"]>;

const REHYPE_PLUGINS: Plugins = [[rehypeKatex, { throwOnError: false, strict: "ignore" }]];

const HeadingExtraContext = createContext<PaperMarkdownProps["renderHeadingExtra"]>(undefined);

// Titles are set in the text face like a paper's; the summary's field names (level 3) are
// interface labels in the sans face, since each one carries its source chips.
const HEADING_STYLE: Record<MarkdownVariant, Record<number, string>> = {
  summary: {
    1: "mb-4 mt-2 font-serif text-[1.75rem] leading-tight text-foreground",
    2: "mb-3 mt-10 font-serif text-2xl leading-snug text-foreground",
    3: "mb-2 mt-9 font-sans text-base font-bold text-foreground",
  },
  manuscript: {
    1: "mb-4 mt-2 font-serif text-[1.75rem] leading-tight text-foreground",
    2: "mb-3 mt-12 font-serif text-2xl leading-snug text-foreground",
    3: "mb-2 mt-8 font-serif text-xl font-semibold leading-snug text-foreground",
  },
  chat: {
    1: "mb-2 mt-3 font-sans text-base font-bold text-foreground",
    2: "mb-2 mt-3 font-sans text-base font-bold text-foreground",
    3: "mb-1 mt-2 font-sans text-[15px] font-bold text-foreground",
  },
};
const MINOR_HEADING = "mb-2 mt-6 font-serif text-lg font-semibold text-foreground";

function textOf(node: ElementContent | Element | undefined): string {
  if (!node) return "";
  if (node.type === "text") return node.value;
  if (node.type === "element") return node.children.map(textOf).join("");
  return "";
}

function isFigureCode(node: ElementContent | undefined): boolean {
  if (!node || node.type !== "element" || node.tagName !== "code") return false;
  const classes = node.properties?.className;
  return Array.isArray(classes) && classes.includes(`language-${FIGURE_LANG}`);
}

function UnverifiedBadge() {
  return (
    <span
      title={UNVERIFIED_TOOLTIP}
      // A proofreader's query: red, underlined in a wavy line, with no box around it.
      className="ml-1 whitespace-nowrap font-sans text-[13px] font-bold text-danger underline decoration-danger decoration-wavy decoration-1 underline-offset-[3px]"
    >
      unverified
      <span className="sr-only">: {UNVERIFIED_TOOLTIP}</span>
    </span>
  );
}

function FigurePlaceholder({ raw }: { raw: string }) {
  const token = parseFigureToken(raw);
  if (!token) return null;
  return (
    <figure className="my-6 border-l-2 border-border bg-surface-2 px-4 py-3 font-sans text-sm">
      <figcaption className="flex flex-wrap items-center justify-between gap-2">
        <span className="flex items-center gap-2 font-medium text-foreground">
          <ImageIcon aria-hidden className="h-4 w-4 text-accent" />
          {figureLabel(token.tag)}
          <span className="tabular-nums text-xs text-subtle">picture {token.index}</span>
        </span>
        <Link href={figureHref(token.index)} className="text-xs font-medium text-accent hover:underline">
          View in Figures
        </Link>
      </figcaption>
      {token.description && (
        <details className="mt-2 text-muted">
          <summary className="cursor-pointer text-xs text-subtle">What the figure shows (vision model description)</summary>
          <p className="mt-2 whitespace-pre-wrap leading-relaxed">{token.description}</p>
        </details>
      )}
    </figure>
  );
}

function makeHeading(variant: MarkdownVariant, level: number) {
  const Tag = `h${level}` as "h1";
  return function Heading({ node, id, children }: { node?: Element; id?: string; children?: React.ReactNode }) {
    const renderExtra = useContext(HeadingExtraContext);
    const text = textOf(node);
    const headingId = id ?? slugify(text);
    return (
      <>
        <Tag id={headingId} className={cn("scroll-mt-20", HEADING_STYLE[variant][level] ?? MINOR_HEADING)}>
          {children}
        </Tag>
        {renderExtra?.({ level, text, id: headingId, line: node?.position?.start.line ?? 0 })}
      </>
    );
  };
}

function makeComponents(variant: MarkdownVariant): Components {
  return {
    h1: makeHeading(variant, 1),
    h2: makeHeading(variant, 2),
    h3: makeHeading(variant, 3),
    h4: makeHeading(variant, 4),
    h5: makeHeading(variant, 5),
    h6: makeHeading(variant, 6),
    p: ({ children }) => <p className={variant === "chat" ? "my-2" : "my-4"}>{children}</p>,
    ul: ({ children }) => <ul className="my-3 list-disc space-y-1 pl-6 marker:text-subtle">{children}</ul>,
    ol: ({ children, start }) => (
      <ol start={start} className="my-3 list-decimal space-y-1 pl-6 marker:text-subtle">
        {children}
      </ol>
    ),
    li: ({ children }) => <li className="pl-1">{children}</li>,
    blockquote: ({ children }) => (
      <blockquote className="my-5 border-l-2 border-border pl-5 italic text-muted">{children}</blockquote>
    ),
    hr: () => <hr className="my-6 border-border" />,
    strong: ({ children }) => <strong className="font-semibold text-foreground">{children}</strong>,
    table: ({ children }) => (
      <div className="custom-scrollbar relative my-6 overflow-x-auto border-y border-border">
        <table className="w-full border-collapse text-left font-sans text-sm tabular-nums">{children}</table>
      </div>
    ),
    thead: ({ children }) => <thead className="bg-surface-2 text-foreground">{children}</thead>,
    th: ({ children, style }) => (
      <th style={style} className="border-b border-border px-3 py-2 font-semibold">
        {children}
      </th>
    ),
    td: ({ children, style }) => (
      <td style={style} className="border-b border-border/60 px-3 py-2 align-top text-muted">
        {children}
      </td>
    ),
    pre: ({ node, children }) => {
      if (isFigureCode(node?.children[0])) return <>{children}</>;
      return (
        <pre className="custom-scrollbar my-4 overflow-x-auto rounded-sm border border-border bg-surface-2 p-3 text-xs">
          {children}
        </pre>
      );
    },
    code: ({ node, className, children }) => {
      if (node && isFigureCode(node)) return <FigurePlaceholder raw={textOf(node)} />;
      return <code className={cn("rounded bg-surface-2 px-1 py-0.5 font-mono text-[0.9em]", className)}>{children}</code>;
    },
    a: ({ node, href, children }) => {
      switch (classifyHref(href)) {
        case "citation":
          return <CitationChip chunkId={href!.slice(CITE_HREF.length)} label={textOf(node)} />;
        case "unverified":
          return <UnverifiedBadge />;
        case "external":
          return (
            <a href={href} target="_blank" rel="noopener noreferrer" className="text-accent underline-offset-2 hover:underline">
              {children}
              <ExternalLink aria-hidden className="ml-0.5 inline h-3 w-3" />
              <span className="sr-only"> (opens in a new tab)</span>
            </a>
          );
        case "internal":
          return (
            <Link href={href!} className="text-accent underline-offset-2 hover:underline">
              {children}
            </Link>
          );
        default:
          return <span>{children}</span>;
      }
    },
    img: ({ src, alt }) => {
      const inApp = typeof src === "string" && src.startsWith("/") && classifyHref(src) === "internal";
      if (variant !== "manuscript" || !inApp) return <span className="text-subtle">[{alt || "image"}]</span>;
      // eslint-disable-next-line @next/next/no-img-element -- an in-app path, sized by the text column
      return <img src={src} alt={alt ?? ""} loading="lazy" className="my-4 max-w-full rounded-sm" />;
    },
  };
}

const COMPONENTS: Record<MarkdownVariant, Components> = {
  summary: makeComponents("summary"),
  manuscript: makeComponents("manuscript"),
  chat: makeComponents("chat"),
};

export function PaperMarkdown({ markdown, variant, renderHeadingExtra, onHeadings, className }: PaperMarkdownProps) {
  const prepared = useMemo(() => prepareMarkdown(markdown, variant), [markdown, variant]);
  // remarkHeadingIds fills the sink while react-markdown parses `prepared` during render.
  const sink = useMemo<HeadingSink>(() => ({ headings: [] }), []);
  const remarkPlugins = useMemo<Plugins>(
    () => [remarkGfm, [remarkMath, { singleDollarTextMath: false }], [remarkHeadingIds, sink]],
    [sink],
  );

  useEffect(() => {
    onHeadings?.(sink.headings);
  }, [prepared, sink, onHeadings]);

  return (
    <div
      className={cn(
        "min-w-0 break-words text-foreground [&_.katex-display]:overflow-x-auto [&_.katex-display]:overflow-y-hidden [&_.katex-display]:py-1",
        // Reading text: the text face in a 50rem column (about 90 characters), serif leading.
        variant === "chat" ? "font-serif text-[17px] leading-[1.6]" : "max-w-[50rem] font-serif text-[1.125rem] leading-[1.65]",
        className,
      )}
    >
      <HeadingExtraContext.Provider value={renderHeadingExtra}>
        <ReactMarkdown remarkPlugins={remarkPlugins} rehypePlugins={REHYPE_PLUGINS} components={COMPONENTS[variant]} skipHtml>
          {prepared}
        </ReactMarkdown>
      </HeadingExtraContext.Provider>
    </div>
  );
}
