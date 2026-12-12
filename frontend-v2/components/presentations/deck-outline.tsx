"use client";

// A loaded deck: title, size and save time, the PPTX download, notices (older format, imported
// run, review notes), the slide outline and the source passages the slides cite.

import { AlertTriangle, Download, Loader2 } from "lucide-react";

import {
  citedSources,
  coreSlides,
  isOldFormat,
  slideCount,
  slideSummary,
  sourceHeading,
  sourceLocations,
  versionLabel,
  type PresentationResult,
  type VersionInfo,
} from "./model";

export const cardClass = "rounded-sm border border-border bg-surface p-4 sm:p-5";

interface DeckOutlineProps {
  result: PresentationResult;
  saved: VersionInfo | undefined;
  downloading: boolean;
  busy: boolean;
  onDownload: () => void;
}

export function DeckOutline({ result, saved, downloading, busy, onDownload }: DeckOutlineProps) {
  const slides = coreSlides(result);
  const sources = citedSources(result, slides);

  return (
    <div className="space-y-6">
      <section className={cardClass} aria-label="Deck">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            <h2 className="text-lg font-semibold text-foreground">{result.plan.paper_title || "Presentation"}</h2>
            <p className="mt-1 text-sm text-muted">
              {slideCount(result)} slides. Text, tables and eligible result charts are editable.
              {saved?.created_at ? ` Saved ${versionLabel(saved)}.` : ""}
            </p>
          </div>
          <button
            type="button"
            onClick={onDownload}
            disabled={busy}
            className="inline-flex items-center gap-1.5 rounded-md border border-accent/40 px-3 py-1.5 text-sm font-semibold text-accent hover:bg-accent/10 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {downloading ? <Loader2 aria-hidden className="h-4 w-4 animate-spin" /> : <Download aria-hidden className="h-4 w-4" />}
            {downloading ? "Downloading…" : "Download PPTX"}
          </button>
        </div>

        {isOldFormat(result) && (
          <p className="mt-3 text-sm text-warn">
            This saved version uses an older presentation format. Its original download remains available. Regenerate to apply
            current formatting.
          </p>
        )}
        {result.recovered && (
          <p className="mt-3 text-sm text-muted">
            This run was imported from CLI outputs. The saved provenance records which execution metadata was available.
          </p>
        )}
        <p className="mt-3 text-xs text-subtle">
          Figures and selected results support the main slides. Speaker notes contain brief talking points and source pages.
        </p>
      </section>

      {result.review.length > 0 && (
        <details className="rounded-sm border border-warn/40 bg-warn/5 p-4">
          <summary className="cursor-pointer text-sm font-medium text-warn">
            <AlertTriangle aria-hidden className="mr-2 inline h-4 w-4" />
            {result.review.length} review {result.review.length === 1 ? "note" : "notes"}
          </summary>
          <ul className="mt-3 space-y-3 text-sm">
            {result.review.map((note) => (
              <li key={note.code}>
                <p className="font-medium text-foreground">
                  {note.title}
                  {note.slides.length > 0 && `, slides ${note.slides.join(", ")}`}
                </p>
                <p className="mt-1 text-muted">{note.message}</p>
              </li>
            ))}
          </ul>
        </details>
      )}

      <section aria-labelledby="slide-outline" className="space-y-3">
        <h2 id="slide-outline" className="text-base font-semibold text-foreground">
          Slide outline
        </h2>
        <ol className="space-y-3">
          {slides.map((slide, i) => (
            <li key={slide.id} className={cardClass}>
              <h3 className="font-medium text-foreground">
                <span className="mr-2 tabular-nums text-sm text-subtle">{i + 1}.</span>
                {slide.title}
              </h3>
              <p className="mt-2 text-sm text-muted">{slideSummary(slide)}</p>
            </li>
          ))}
        </ol>
      </section>

      {sources.length > 0 && (
        <details className={cardClass}>
          <summary className="cursor-pointer text-sm font-medium text-muted hover:text-foreground">
            Source passages for these slides ({sources.length})
          </summary>
          <div className="mt-4 space-y-3">
            {sources.map((source) => (
              <article key={source.id} id={`source-${encodeURIComponent(source.id)}`} className="scroll-mt-5 rounded-sm border border-border p-4">
                <h3 className="text-sm font-medium text-accent">{sourceHeading(source)}</h3>
                <p className="mt-2 whitespace-pre-wrap text-sm text-muted">{source.text || "Original source text unavailable."}</p>
                {sourceLocations(source) && <p className="mt-2 break-words text-xs text-subtle">{sourceLocations(source)}</p>}
              </article>
            ))}
          </div>
        </details>
      )}
    </div>
  );
}
