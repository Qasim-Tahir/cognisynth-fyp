"use client";

// A full-size view of one figure, as a native modal <dialog>: the browser traps focus inside,
// closes it on Escape and gives focus back to the card that opened it. Left / Right arrows
// (and the buttons) step through the figures; clicking the backdrop closes it.

import { useEffect, useRef } from "react";
import { ChevronLeft, ChevronRight, ExternalLink, X } from "lucide-react";

import { figureLabel } from "@/lib/markdown-prep";

import { figureTitle, pagesLabel, type FigureItem } from "./model";

interface LightboxProps {
  figures: FigureItem[];
  /** Position of the open figure in `figures`. */
  position: number;
  /** Absolute image URL for a figure. */
  src: (figure: FigureItem) => string;
  /** One step through the ring; the parent applies it to its latest position, so fast key repeats don't collapse. */
  onStep: (delta: 1 | -1) => void;
  onClose: () => void;
  /**
   * The card button that opened the lightbox. Focus goes back to it when the dialog goes away; the
   * page sets it from the click, because Safari and Firefox don't focus a button on click.
   */
  opener: HTMLElement | null;
}

const iconButton =
  "inline-flex h-9 w-9 items-center justify-center rounded-md border border-border bg-surface text-foreground hover:bg-surface-2";

export function Lightbox({ figures, position, src, onStep, onClose, opener }: LightboxProps) {
  const dialog = useRef<HTMLDialogElement>(null);
  const figure = figures[position];

  useEffect(() => {
    const element = dialog.current;
    if (!element) return;
    if (!element.open) element.showModal();
    // No close() here: under StrictMode (next dev) the cleanup runs between two mounts, and a
    // close() would queue a `close` event that arrives after the dialog was reopened. Removing a
    // modal <dialog> from the page takes it out of the top layer by itself.
    return () => opener?.focus({ preventScroll: true });
  }, [opener]);

  if (!figure) return null;

  const step = onStep;
  const title = `${figureLabel(figure.tag)} · ${figureTitle(figure)}`;
  const pages = pagesLabel(figure.pages);
  const url = src(figure);

  return (
    <dialog
      ref={dialog}
      aria-labelledby="figure-lightbox-title"
      onClose={() => {
        // Under React StrictMode (next dev) the effect's cleanup closes the dialog and the effect
        // reopens it; the cleanup's `close` event arrives late. Only a dialog that is really
        // closed (Escape, the buttons, the backdrop) closes the lightbox.
        if (!dialog.current?.open) onClose();
      }}
      onClick={(e) => {
        if (e.target === dialog.current) dialog.current?.close();
      }}
      onKeyDown={(e) => {
        if (figures.length < 2) return;
        if (e.key === "ArrowRight") {
          e.preventDefault();
          step(1);
        } else if (e.key === "ArrowLeft") {
          e.preventDefault();
          step(-1);
        }
      }}
      className="m-auto h-[min(100dvh-1rem,56rem)] w-[min(100vw-1rem,72rem)] max-w-none overscroll-contain rounded-sm border border-border bg-surface p-0 text-foreground backdrop:bg-background/90"
    >
      <div className="flex h-full min-h-0 flex-col gap-3 p-3 sm:p-4">
        <div className="flex items-center gap-2">
          <h2 id="figure-lightbox-title" className="min-w-0 flex-1 truncate text-sm font-semibold">
            {title}
            {pages && <span className="ml-2 font-normal text-subtle">{pages}</span>}
          </h2>
          <span aria-live="polite" className="text-xs text-subtle">
            {position + 1} of {figures.length}
          </span>
          <a
            href={url}
            target="_blank"
            rel="noopener noreferrer"
            className={iconButton}
            aria-label="Open the image in a new tab"
            title="Open the image in a new tab"
          >
            <ExternalLink aria-hidden className="h-4 w-4" />
          </a>
          <button type="button" onClick={() => dialog.current?.close()} className={iconButton} aria-label="Close">
            <X aria-hidden className="h-4 w-4" />
          </button>
        </div>

        <div className="relative flex min-h-0 flex-1 items-center justify-center rounded-sm bg-background">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            key={url}
            src={url}
            alt={`${title}${pages ? `, ${pages}` : ""}`}
            className="max-h-full max-w-full object-contain"
          />
          {figures.length > 1 && (
            <>
              <button
                type="button"
                onClick={() => step(-1)}
                className={`${iconButton} absolute left-2 top-1/2 -translate-y-1/2`}
                aria-label="Previous figure"
              >
                <ChevronLeft aria-hidden className="h-5 w-5" />
              </button>
              <button
                type="button"
                onClick={() => step(1)}
                className={`${iconButton} absolute right-2 top-1/2 -translate-y-1/2`}
                aria-label="Next figure"
              >
                <ChevronRight aria-hidden className="h-5 w-5" />
              </button>
            </>
          )}
        </div>

        {figure.label && (
          <p className="max-h-[22%] overflow-y-auto text-sm leading-relaxed text-muted custom-scrollbar">{figure.label}</p>
        )}
      </div>
    </dialog>
  );
}
