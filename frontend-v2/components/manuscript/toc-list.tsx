"use client";

// The table of contents list: indented links to `#id`, the current section highlighted.

import { cn } from "@/lib/utils";

import type { TocItem } from "./toc";

// Static class names (Tailwind reads them at build time), one per indent step.
const INDENT = ["pl-2", "pl-5", "pl-8"];

export function TocList({
  items,
  activeId,
  onSelect,
  label = "Table of contents",
}: {
  items: TocItem[];
  activeId: string | null;
  onSelect: (id: string) => void;
  label?: string;
}) {
  return (
    <nav aria-label={label}>
      <ul className="space-y-0.5 text-sm">
        {items.map((item) => {
          const active = item.id === activeId;
          return (
            <li key={item.id}>
              <a
                href={`#${item.id}`}
                onClick={() => onSelect(item.id)}
                aria-current={active ? "location" : undefined}
                className={cn(
                  "block break-words rounded-md border-l-2 py-1.5 pr-2 leading-snug transition-colors lg:py-1",
                  INDENT[Math.min(item.depth, INDENT.length - 1)],
                  item.level === 1 && "font-medium",
                  active
                    ? "border-accent bg-accent/10 text-accent"
                    : "border-transparent text-muted hover:border-border hover:text-foreground",
                )}
              >
                {item.text}
              </a>
            </li>
          );
        })}
      </ul>
    </nav>
  );
}
