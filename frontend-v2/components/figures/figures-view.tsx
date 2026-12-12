"use client";

// The Figures page body: the pictures the parser kept (GET /api/figures, pinned to the selected
// run), numbered and anchored by picture index. `/figures#picture-N` scrolls to picture N once
// the figures have loaded.

import { useCallback, useEffect, useState, useSyncExternalStore } from "react";

import { EmptyState, ErrorState, LoadingState } from "@/components/ui/states";
import { usePaper } from "@/context/paper-context";
import { ApiError, StaleRunError, apiUrl } from "@/lib/api";

import { FigureCard } from "./figure-card";
import { Lightbox } from "./lightbox";
import { indexFromHash, parseFigures, stepIndex, type FigureItem } from "./model";

type Loaded = { key: string; figures: FigureItem[] } | { key: string; error: unknown };

function subscribeHash(onChange: () => void): () => void {
  window.addEventListener("hashchange", onChange);
  window.addEventListener("popstate", onChange);
  return () => {
    window.removeEventListener("hashchange", onChange);
    window.removeEventListener("popstate", onChange);
  };
}

const readHash = () => window.location.hash;
const serverHash = () => "";

/** The image URL already carries the run identity; it only needs the API origin. */
const imageSrc = (figure: FigureItem) => apiUrl(figure.url);

export function FiguresView() {
  const { runId } = usePaper();
  // Keyed by run: another paper starts with no open lightbox.
  return <FiguresBody key={runId ?? "none"} />;
}

function FiguresBody() {
  const { runId, fetchRun } = usePaper();
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [reload, setReload] = useState(0);
  const [open, setOpen] = useState<number | null>(null);
  const [opener, setOpener] = useState<HTMLElement | null>(null); // the card button that opened the lightbox
  const hash = useSyncExternalStore(subscribeHash, readHash, serverHash);

  const key = `${runId}:${reload}`;

  useEffect(() => {
    let current = true;
    fetchRun<unknown>("/api/figures").then(
      (body) => {
        if (!current) return;
        const figures = parseFigures(body);
        setLoaded(
          figures ? { key, figures } : { key, error: new Error("The server answered with something that is not a list of figures.") },
        );
      },
      (error: unknown) => {
        if (current && !(error instanceof StaleRunError)) setLoaded({ key, error });
      },
    );
    return () => {
      current = false;
    };
  }, [key, fetchRun]);

  const current = loaded?.key === key ? loaded : null;
  const figures = current && "figures" in current ? current.figures : null;
  const target = indexFromHash(hash);

  // Scroll to the figure the hash names once its card exists (the cards appear after the fetch).
  useEffect(() => {
    if (!figures || target === null) return;
    const card = document.getElementById(`picture-${target}`);
    if (!card) return;
    card.scrollIntoView({ block: "start" });
    card.focus({ preventScroll: true });
  }, [figures, target]);

  const close = useCallback(() => setOpen(null), []);

  if (current === null) return <LoadingState label="Loading figures…" />;
  if ("error" in current)
    return (
      <ErrorState
        error={current.error}
        title={current.error instanceof ApiError && current.error.unreachable ? undefined : "Could not load the figures"}
        onRetry={() => {
          setLoaded(null);
          setReload((n) => n + 1);
        }}
      />
    );
  if (!figures || figures.length === 0)
    return (
      <EmptyState title="No figures were extracted from this paper">
        The parser kept no diagrams, charts or tables as pictures. Logos and page furniture are left out.
      </EmptyState>
    );

  // The URL names a picture the parser did not keep (a logo, page furniture, or no such picture).
  const missing = target !== null && !figures.some((figure) => figure.pictureIndex === target);

  return (
    <div>
      {missing && (
        <p role="status" className="mb-4 rounded-md border border-warn/40 bg-warn/10 px-3 py-2 text-sm text-warn">
          Picture {target} isn&apos;t kept as a figure in this paper.
        </p>
      )}
      <p className="mb-4 text-sm text-subtle">
        {figures.length} {figures.length === 1 ? "figure" : "figures"}. Numbers are the paper&apos;s picture indices, the
        same ones the manuscript links to.
      </p>
      <div className="grid grid-cols-1 gap-4 sm:gap-6 md:grid-cols-2 xl:grid-cols-3">
        {figures.map((figure, position) => (
          <FigureCard
            key={figure.url}
            figure={figure}
            src={imageSrc(figure)}
            targeted={figure.pictureIndex !== null && figure.pictureIndex === target}
            onOpen={(button) => {
              setOpener(button);
              setOpen(position);
            }}
          />
        ))}
      </div>
      {open !== null && figures[open] && (
        <Lightbox
          figures={figures}
          position={open}
          src={imageSrc}
          onStep={(delta) => setOpen((at) => (at === null ? at : stepIndex(at, delta, figures.length)))}
          onClose={close}
          opener={opener}
        />
      )}
    </div>
  );
}
