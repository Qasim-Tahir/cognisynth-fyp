"use client";

// A reading text beside a sticky table of contents built from its headings (the manuscript and
// the summary). Below `lg` the contents are a disclosure above the text; from `lg` they are a
// 15rem sticky column on the left. With no headings the text starts at the edge.

import { useEffect, useMemo, useRef, useState } from "react";
import { ChevronDown, ListTree } from "lucide-react";

import type { HeadingEntry } from "@/components/markdown/paper-markdown";
import { cn } from "@/lib/utils";

import { buildToc } from "./toc";
import { TocList } from "./toc-list";
import { useActiveHeading } from "./use-active-heading";

export function ContentsLayout({
  headings,
  id,
  children,
}: {
  /** The headings the text reported (PaperMarkdown's `onHeadings`). */
  headings: HeadingEntry[];
  /** A page-unique id prefix for the mobile disclosure. */
  id: string;
  /** The text; it goes in the second column when there are contents. */
  children: React.ReactNode;
}) {
  const [open, setOpen] = useState(false);
  const items = useMemo(() => buildToc(headings), [headings]);
  const [activeId, choose] = useActiveHeading(useMemo(() => items.map((item) => item.id), [items]));

  // A long list scrolls on its own in the sticky column: keep the current section in view there.
  // (Only the column's scrollTop changes, never the page's, so reading isn't disturbed.)
  const column = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const box = column.current;
    const link = box?.querySelector<HTMLElement>("[aria-current]");
    if (!box || !link || box.offsetParent === null) return;
    const outer = box.getBoundingClientRect();
    const inner = link.getBoundingClientRect();
    if (inner.top < outer.top || inner.bottom > outer.bottom) box.scrollTop += inner.top - outer.top - outer.height / 3;
  }, [activeId]);

  const select = (headingId: string) => {
    choose(headingId);
    setOpen(false);
  };
  const mobileId = `${id}-toc-mobile`;

  // `relative`: KaTeX's hidden MathML (and other sr-only text) is absolutely positioned. Without a
  // positioned ancestor inside <main>, each one overflows the window, which then scrolls (and a
  // `#id` jump moves the whole app shell up) once the text is long.
  return (
    <div className={cn("relative", items.length > 0 && "lg:grid lg:grid-cols-[15rem_minmax(0,1fr)] lg:gap-10")}>
      {items.length > 0 && (
        <aside aria-label="Contents">
          {/* Below lg: a disclosure above the text. */}
          <div className="mb-6 rounded-sm border border-border bg-surface lg:hidden">
            <button
              type="button"
              onClick={() => setOpen((value) => !value)}
              aria-expanded={open}
              aria-controls={mobileId}
              className="flex w-full items-center justify-between gap-2 rounded-sm px-3 py-2.5 text-sm font-medium text-foreground"
            >
              <span className="inline-flex items-center gap-2">
                <ListTree aria-hidden className="h-4 w-4 text-accent" /> Contents
                <span className="text-xs font-normal text-subtle">({items.length})</span>
              </span>
              <ChevronDown aria-hidden className={cn("h-4 w-4 text-subtle transition-transform", open && "rotate-180")} />
            </button>
            {open && (
              <div id={mobileId} className="custom-scrollbar max-h-[60dvh] overflow-y-auto border-t border-border p-2">
                <TocList items={items} activeId={activeId} onSelect={select} />
              </div>
            )}
          </div>
          {/* From lg: a sticky column that scrolls on its own when the list is long. */}
          <div ref={column} className="custom-scrollbar sticky top-6 hidden max-h-[calc(100dvh-3rem)] overflow-y-auto pr-1 lg:block">
            <p className="mb-2 flex items-center gap-2 px-2 text-xs font-semibold text-subtle">
              <ListTree aria-hidden className="h-3.5 w-3.5" /> Contents
            </p>
            <TocList items={items} activeId={activeId} onSelect={select} />
          </div>
        </aside>
      )}
      <div className={cn("min-w-0", items.length > 0 && "lg:col-start-2")}>{children}</div>
    </div>
  );
}
