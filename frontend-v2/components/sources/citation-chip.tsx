"use client";

// A citation chip: opens the cited passage with its page and section, and a link to the
// PDF page. Ported from frontend/components/cognisynth/sources.tsx; the passage comes from
// the selected run only (lib/chunks.ts), so an old answer's chip can't open another paper.

import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { ExternalLink, FileText, Image as ImageIcon, Table2 } from "lucide-react";

import { usePaper } from "@/context/paper-context";
import { describeError, type RunIdentity } from "@/lib/api";
import { fetchChunk, type ChunkInfo } from "@/lib/chunks";

const POPOVER_W = 416;
const PREVIEW_CHARS = 900;

interface ChipProps {
  chunkId: string;
  label: string;
  title?: string;
}

/**
 * Keyed by run and chunk: when the paper changes (or the chip is reused for another chunk),
 * the popover closes and its passage and error are dropped instead of showing stale text.
 */
export function CitationChip(props: ChipProps) {
  const { identity, runUrl } = usePaper();
  return (
    <Chip key={`${identity?.run_id ?? "none"}:${props.chunkId}`} {...props} identity={identity} pdfUrl={runUrl("/api/paper.pdf")} />
  );
}

function Chip({
  chunkId,
  label,
  title,
  identity,
  pdfUrl,
}: ChipProps & { identity: RunIdentity | null; pdfUrl: string | null }) {
  const [anchor, setAnchor] = useState<DOMRect | null>(null);
  const [info, setInfo] = useState<ChunkInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const button = useRef<HTMLButtonElement>(null);
  const panel = useRef<HTMLDivElement>(null);
  const open = anchor !== null;

  useEffect(() => {
    if (!open) return;
    let alive = true;
    if (identity) {
      fetchChunk(identity, chunkId)
        .then((chunk) => {
          if (alive) setInfo(chunk);
        })
        .catch((e: unknown) => {
          if (alive) setError(describeError(e));
        });
    }
    panel.current?.focus(); // keyboard users land in the popover, next to "Open page"
    const dismiss = () => setAnchor(null);
    const close = (e: Event) => {
      const target = e.target as Node;
      if (!button.current?.contains(target) && !panel.current?.contains(target)) setAnchor(null);
    };
    const escape = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setAnchor(null);
        button.current?.focus();
      }
    };
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", escape);
    // The anchor moved: close rather than float in the wrong place.
    window.addEventListener("scroll", close, true);
    window.addEventListener("resize", dismiss);
    document.addEventListener("fullscreenchange", dismiss);
    return () => {
      alive = false;
      document.removeEventListener("mousedown", close);
      document.removeEventListener("keydown", escape);
      window.removeEventListener("scroll", close, true);
      window.removeEventListener("resize", dismiss);
      document.removeEventListener("fullscreenchange", dismiss);
    };
  }, [open, chunkId, identity]);

  // Rendered into <body> with fixed coordinates: scrolling panels and transforms would clip
  // or offset an absolutely positioned popover.
  let style: React.CSSProperties = {};
  if (anchor) {
    const width = Math.min(POPOVER_W, window.innerWidth - 32);
    const left = Math.min(Math.max(16, anchor.left + anchor.width / 2 - width / 2), window.innerWidth - width - 16);
    const above = anchor.top > window.innerHeight / 2;
    style = above
      ? { position: "fixed", left, width, bottom: window.innerHeight - anchor.top + 8 }
      : { position: "fixed", left, width, top: anchor.bottom + 8 };
  }

  const toggle = () => {
    if (open) return setAnchor(null);
    setError(null);
    setAnchor(button.current?.getBoundingClientRect() ?? null);
  };

  return (
    <>
      <button
        ref={button}
        type="button"
        onClick={toggle}
        disabled={!identity}
        aria-expanded={open}
        aria-label={title || `Source ${chunkId}`}
        title={title || `Source ${chunkId}`}
        className="highlight mx-0.5 inline-flex min-w-[1.25rem] items-center justify-center px-1 py-px align-baseline font-sans text-[12px] font-bold leading-[1.35] tabular-nums hover:underline hover:underline-offset-2 disabled:opacity-60"
      >
        {label}
      </button>
      {open &&
        createPortal(
          <div
            ref={panel}
            tabIndex={-1}
            onBlur={(e) => {
              // Tabbing out of the popover closes it.
              const next = e.relatedTarget as Node | null;
              if (next && !panel.current?.contains(next) && !button.current?.contains(next)) setAnchor(null);
            }}
            role="dialog"
            aria-label={`Source passage ${chunkId}`}
            style={style}
            className="z-[2000] rounded-sm border border-border bg-surface p-4 text-left font-sans text-[13px] text-foreground shadow-slip"
          >
            {!info && !error && <span className="text-muted">Loading source…</span>}
            {error && (
              <span className="text-danger">
                Could not load {chunkId}: {error}
              </span>
            )}
            {info && <ChunkPreview info={info} pdfUrl={pdfUrl} />}
          </div>,
          // In full screen only the full-screen element's subtree is drawn (the graph view).
          document.fullscreenElement ?? document.body,
        )}
    </>
  );
}

function ChunkPreview({ info, pdfUrl }: { info: ChunkInfo; pdfUrl: string | null }) {
  const Icon = info.type === "table" ? Table2 : info.type === "picture" ? ImageIcon : FileText;
  const pages =
    info.pages.length > 1 ? `pp. ${info.pages[0]}–${info.pages[info.pages.length - 1]}` : info.page ? `p. ${info.page}` : "";
  return (
    <span className="block">
      <span className="mb-2 flex items-start gap-1.5 text-[13px] font-semibold text-foreground">
        <Icon aria-hidden className="mt-0.5 h-3.5 w-3.5 shrink-0 text-subtle" />
        <span>
          {pages && <span className="highlight px-0.5">{pages}</span>}
          {pages && info.section ? ", " : ""}
          {info.section || (!pages && info.id)}
        </span>
      </span>
      {/* The paper's own words, so they are set in the text face. */}
      <span className="custom-scrollbar block max-h-56 overflow-y-auto whitespace-pre-wrap font-serif text-[15px] leading-relaxed text-foreground">
        {info.text.length > PREVIEW_CHARS ? `${info.text.slice(0, PREVIEW_CHARS)}…` : info.text}
      </span>
      <span className="mt-3 flex items-center justify-between border-t border-border pt-2 text-xs text-subtle">
        <span className="font-mono">{info.id}</span>
        {info.pdf_available && pdfUrl && (
          <a
            href={`${pdfUrl}${info.page ? `#page=${info.page}` : ""}`}
            target="_blank"
            rel="noopener noreferrer"
            className="flex items-center gap-1 font-semibold text-accent hover:underline"
          >
            Open page {info.page ?? ""} <ExternalLink aria-hidden className="h-3 w-3" />
          </a>
        )}
      </span>
    </span>
  );
}
