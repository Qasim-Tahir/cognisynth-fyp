"use client";

// The Presentations page body. Saved decks load with GET; Generate / Regenerate POST (once, on
// a click). The deck on screen is remembered for the run (use-presentations.ts), and every deck
// is checked against the selected paper's runId + paperSha256 before it is shown.

import { RefreshCw, X } from "lucide-react";

import { EmptyState, ErrorState, LoadingState } from "@/components/ui/states";
import { usePaper } from "@/context/paper-context";
import { ApiError, describeError } from "@/lib/api";

import { Controls } from "./controls";
import { DeckOutline, cardClass } from "./deck-outline";
import { PROFILES } from "./model";
import { usePresentations } from "./use-presentations";

/** Keyed by run: another paper starts from its own remembered deck, never this one's. */
export function PresentationsView() {
  const { runId } = usePaper();
  return <PresentationsBody key={runId ?? "none"} />;
}

function PresentationsBody() {
  const { paper, pipelineRunning } = usePaper();
  const { state, selectProfile, reloadSaved, chooseVersion, generate, download, dismissError } = usePresentations();
  const { profile, versions, result, busy, error } = state;

  if (paper && paper.status !== "complete")
    return (
      <EmptyState title="This paper is not finished yet">
        Paper status: {paper.status}. Presentations are built from a completed run.
      </EmptyState>
    );

  const saved = result ? versions.find((v) => v.version === result.version) : undefined;
  const profileLabel = PROFILES.find((p) => p.value === profile)?.label.toLowerCase() ?? profile;
  const unreachable = error instanceof ApiError && error.unreachable;
  // A failed listing with nothing to show is a full error state; otherwise a banner above the deck.
  const fullError = error !== null && result === null && busy === null;

  return (
    <div className="space-y-6">
      <section className={cardClass}>
        <h2 className="text-base font-semibold text-foreground">{paper?.title || "Selected paper"}</h2>
        <p className="mt-1 mb-4 text-sm text-muted">Paper ready. Saved decks load automatically. A missing length can be generated once.</p>
        <Controls
          profile={profile}
          versions={versions}
          result={result}
          busy={busy}
          pipelineRunning={pipelineRunning}
          onProfile={selectProfile}
          onVersion={chooseVersion}
          onGenerate={generate}
          onReload={reloadSaved}
        />
      </section>

      {busy === "building" && (
        <p role="status" className="flex items-center gap-2 text-sm text-muted">
          Planning, checking source references and saving the presentation…
        </p>
      )}

      {error !== null && !fullError && (
        <div role="alert" className="flex items-start gap-3 rounded-sm border border-danger/40 bg-danger/10 p-4 text-sm">
          <div className="min-w-0 flex-1">
            <p className="font-medium text-danger">{unreachable ? "The server is unreachable" : "That did not work"}</p>
            <p className="mt-1 break-words text-muted">{describeError(error)}</p>
            {unreachable && (
              <button type="button" onClick={reloadSaved} className="mt-2 inline-flex items-center gap-1.5 font-medium text-accent hover:underline">
                <RefreshCw aria-hidden className="h-3.5 w-3.5" /> Retry
              </button>
            )}
          </div>
          <button type="button" onClick={dismissError} aria-label="Dismiss" className="rounded p-1 text-muted hover:text-foreground">
            <X aria-hidden className="h-4 w-4" />
          </button>
        </div>
      )}

      {fullError ? (
        <ErrorState
          error={error}
          title={unreachable ? undefined : "Could not load the saved presentations"}
          onRetry={reloadSaved}
        />
      ) : busy === "listing" && result === null ? (
        <LoadingState label="Loading saved decks…" />
      ) : result ? (
        <DeckOutline result={result} saved={saved} downloading={busy === "downloading"} busy={busy !== null} onDownload={download} />
      ) : (
        busy !== "building" && (
          <EmptyState title={`No saved ${profileLabel} deck yet`}>
            Generate one to see its slide outline here. It is saved with this paper, so later visits load it without a model call.
          </EmptyState>
        )
      )}
    </div>
  );
}
