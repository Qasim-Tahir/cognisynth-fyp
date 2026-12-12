"use client";

// One figure: the image (opens the lightbox), its tag, picture number and pages, and the
// vision model's description, always visible under the image (clamped; click to expand).
// The card carries `id="picture-N"` so `/figures#picture-N` from the manuscript lands on it.

import { useState } from "react";
import { ExternalLink, Maximize2 } from "lucide-react";

import { figureLabel } from "@/lib/markdown-prep";
import { cn } from "@/lib/utils";

import { figureAnchor, figureTitle, isLongDescription, pagesLabel, type FigureItem } from "./model";

interface FigureCardProps {
  figure: FigureItem;
  src: string;
  /** This card is the target of the URL hash. */
  targeted: boolean;
  /** Called with the button that was clicked, so the lightbox can give focus back to it. */
  onOpen: (opener: HTMLElement) => void;
}

export function FigureCard({ figure, src, targeted, onOpen }: FigureCardProps) {
  const [expanded, setExpanded] = useState(false);
  const long = isLongDescription(figure.label);
  const pages = pagesLabel(figure.pages);
  const title = figureTitle(figure);

  return (
    <article
      id={figure.pictureIndex === null ? undefined : figureAnchor(figure.pictureIndex)}
      tabIndex={-1}
      aria-label={`${figureLabel(figure.tag)}, ${title}`}
      className={cn(
        "flex min-w-0 scroll-mt-4 flex-col overflow-hidden rounded-sm border bg-surface outline-none",
        targeted ? "border-accent ring-1 ring-accent" : "border-border hover:border-accent/50",
      )}
    >
      <button
        type="button"
        onClick={(e) => onOpen(e.currentTarget)}
        aria-label={`Enlarge ${title}`}
        className="group relative flex h-64 items-center justify-center bg-background p-3"
      >
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={src}
          alt={`${figureLabel(figure.tag)}, ${title}${pages ? `, ${pages}` : ""}`}
          loading="lazy"
          className="max-h-full max-w-full object-contain"
        />
        <Maximize2
          aria-hidden
          className="absolute right-2 top-2 h-4 w-4 rounded bg-surface/80 p-0.5 text-muted opacity-0 transition-opacity group-hover:opacity-100 group-focus-visible:opacity-100"
        />
      </button>

      <div className="flex flex-1 flex-col gap-2 border-t border-border p-4">
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
          <h2 className="font-serif text-[17px] text-foreground">{title}</h2>
          <span className="text-[13px] text-subtle">{figureLabel(figure.tag)}</span>
          {pages && <span className="text-xs text-subtle">{pages}</span>}
          <a
            href={src}
            target="_blank"
            rel="noopener noreferrer"
            className="ml-auto text-accent hover:text-foreground"
            aria-label={`Open ${title} in a new tab`}
            title="Open the image in a new tab"
          >
            <ExternalLink aria-hidden className="h-4 w-4" />
          </a>
        </div>

        {figure.label ? (
          <>
            <p className={cn("text-sm leading-relaxed text-muted", long && !expanded && "line-clamp-3")}>{figure.label}</p>
            {long && (
              <button
                type="button"
                onClick={() => setExpanded((open) => !open)}
                aria-expanded={expanded}
                className="self-start text-xs font-medium text-accent hover:underline"
              >
                {expanded ? "Show less" : "Show full description"}
              </button>
            )}
          </>
        ) : (
          <p className="text-sm text-subtle">No description was generated for this figure.</p>
        )}
      </div>
    </article>
  );
}
