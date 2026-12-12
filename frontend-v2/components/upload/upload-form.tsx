"use client";

// The upload form: choose a PDF, see what was chosen, learn whether the library already
// has these exact bytes (so a repeat costs no LLM quota), then start the real upload.

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { AlertTriangle, ArrowRight, FileText, Loader2, X } from "lucide-react";

import { usePaper } from "@/context/paper-context";
import { findLibraryMatch, formatFileSize, formatRunDate, sha256Hex, validatePdf } from "@/lib/upload-file";

import { DropZone } from "./drop-zone";
import { primaryButton, secondaryButton } from "./styles";

export function UploadForm({
  onStart,
  notice = null,
  onChoose,
}: {
  onStart: (file: File) => void;
  /** A message from the last attempt ("The server is busy…"), shown until a file is chosen. */
  notice?: string | null;
  onChoose?: () => void;
}) {
  const router = useRouter();
  const paper = usePaper();
  const [picked, setPicked] = useState<File | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);
  const [hashed, setHashed] = useState<{ file: File; sha: string | null } | null>(null);

  // Hash the chosen file in the browser; a result for an older choice is dropped.
  useEffect(() => {
    if (!picked) return;
    let stale = false;
    void sha256Hex(picked).then((sha) => {
      if (!stale) setHashed({ file: picked, sha });
    });
    return () => {
      stale = true;
    };
  }, [picked]);

  const choose = (file: File) => {
    onChoose?.();
    const check = validatePdf(file);
    if (!check.ok) {
      setFileError(check.message);
      return; // keep the previous valid choice, if any
    }
    setFileError(null);
    setPicked(file);
  };

  const libraryLoading = paper.status === "loading";
  const hashing = picked !== null && hashed?.file !== picked;
  const match = picked && hashed?.file === picked ? findLibraryMatch(paper.library, hashed.sha) : null;
  const checking = picked !== null && (hashing || libraryLoading);
  const matchDate = match ? formatRunDate(match) : "";

  const openMatch = async () => {
    if (!match) return;
    await paper.select(match);
    router.push("/summary");
  };

  return (
    <div className="space-y-5">
      <DropZone onFile={choose} />

      {(fileError ?? notice) && (
        <p role="alert" className="flex items-start gap-2 rounded-sm border border-danger/30 bg-danger/10 px-4 py-3 text-sm text-foreground">
          <AlertTriangle aria-hidden className="mt-0.5 h-4 w-4 shrink-0 text-danger" />
          {fileError ?? notice}
        </p>
      )}

      {picked && (
        <div className="space-y-4 rounded-sm border border-border bg-surface p-4">
          <div className="flex items-start gap-3">
            <FileText aria-hidden className="mt-0.5 h-5 w-5 shrink-0 text-accent" />
            <div className="min-w-0 flex-1">
              <p className="break-words font-medium text-foreground">{picked.name}</p>
              <p className="text-sm text-muted">{formatFileSize(picked.size)}</p>
            </div>
            <button
              type="button"
              onClick={() => {
                setPicked(null);
                setHashed(null);
              }}
              aria-label={`Remove ${picked.name}`}
              className="rounded-md p-1 text-subtle hover:text-foreground focus-visible:outline-2 focus-visible:outline-accent"
            >
              <X aria-hidden className="h-4 w-4" />
            </button>
          </div>

          {checking && (
            <p role="status" className="flex items-center gap-2 text-sm text-muted">
              <Loader2 aria-hidden className="h-4 w-4 motion-safe:animate-spin" /> Checking the saved papers…
            </p>
          )}

          {match ? (
            <div role="status" className="space-y-3 rounded-sm border border-ok/30 bg-ok/5 p-4">
              <p className="text-sm text-foreground">
                This PDF was already processed{matchDate ? ` on ${matchDate}` : ""}.
                {match.research_complete === false && " That run has a partial summary."} Opening it costs nothing;
                processing again runs the whole pipeline and uses model quota.
              </p>
              <div className="flex flex-wrap items-center gap-2">
                <button type="button" onClick={() => void openMatch()} className={primaryButton}>
                  Open saved run <ArrowRight aria-hidden className="h-4 w-4" />
                </button>
                <button type="button" onClick={() => onStart(picked)} className={secondaryButton}>
                  Process again
                </button>
              </div>
            </div>
          ) : (
            <button type="button" disabled={checking} onClick={() => onStart(picked)} className={primaryButton}>
              Process paper <ArrowRight aria-hidden className="h-4 w-4" />
            </button>
          )}
          {!match && (
            <p className="text-xs text-subtle">
              Processing takes 13 to 20 minutes on a CPU with free-tier quotas. You can leave this page; the run continues.
            </p>
          )}
        </div>
      )}

      <OpenLastPaper />
    </div>
  );
}

/** "Open last processed paper": enabled once a paper is loaded, otherwise says why not. */
function OpenLastPaper() {
  const { status, paper } = usePaper();
  const router = useRouter();
  const reason =
    status === "loading"
      ? "Loading the saved papers…"
      : status === "empty"
        ? "No paper has been processed yet."
        : status === "error"
          ? "The saved papers could not be loaded."
          : null;
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-t border-border pt-5">
      <button
        type="button"
        disabled={status !== "ready"}
        aria-describedby="open-last-hint"
        onClick={() => router.push("/summary")}
        className={secondaryButton}
      >
        Open last processed paper
      </button>
      <span id="open-last-hint" className="min-w-0 text-sm text-muted">
        {reason ?? (paper ? <span className="line-clamp-2">{paper.title}</span> : null)}
      </span>
    </div>
  );
}
