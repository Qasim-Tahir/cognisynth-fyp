"use client";

// Shown above the conversation whenever chat can't take a question. The server answers for
// one saved paper at a time; "Activate chat" is the only thing that switches it, and only a
// click does that. Never shown when chat is active.

import { AlertTriangle, Loader2, Power, RefreshCw } from "lucide-react";

import { describeError } from "@/lib/api";

import type { Availability } from "./availability";
import type { ActivationState } from "./chat-controller";

const BUTTON =
  "inline-flex items-center gap-1.5 rounded-md border border-accent/40 px-3 py-1.5 text-sm font-medium text-accent hover:bg-accent/10 disabled:cursor-not-allowed disabled:opacity-50 disabled:hover:bg-transparent";

function Shell({ children, tone = "info" }: { children: React.ReactNode; tone?: "info" | "danger" }) {
  return (
    <section
      aria-label="Chat activation"
      className={`mb-4 rounded-sm border p-4 text-sm ${tone === "danger" ? "border-danger/40 bg-danger/5" : "border-border bg-surface"}`}
    >
      {children}
    </section>
  );
}

export function ActivationPanel({
  state,
  activation,
  otherTitle,
  onActivate,
  onRecheck,
}: {
  state: Availability;
  activation: ActivationState;
  /** Title of the paper chat is currently active for, when it isn't this one. */
  otherTitle: string | null;
  onActivate: () => void;
  onRecheck: () => void;
}) {
  switch (state.kind) {
    case "active":
    case "none":
      return null;
    case "checking":
      return (
        <p className="mb-4 flex items-center gap-2 text-sm text-muted">
          <Loader2 aria-hidden className="h-4 w-4 animate-spin" /> Checking whether chat is active for this paper…
        </p>
      );
    case "blocked":
      return (
        <Shell>
          <p className="text-muted">{state.reason}</p>
        </Shell>
      );
    case "busy":
      return (
        <Shell>
          <p className="text-muted">{state.reason} This page looks again every few seconds.</p>
          <button type="button" onClick={onRecheck} className={`${BUTTON} mt-3`}>
            <RefreshCw aria-hidden className="h-3.5 w-3.5" /> Check again
          </button>
        </Shell>
      );
    case "unknown":
      return (
        <Shell tone="danger">
          <p className="flex items-start gap-2 font-medium text-danger">
            <AlertTriangle aria-hidden className="mt-0.5 h-4 w-4 shrink-0" /> Chat status could not be read
          </p>
          <p className="mt-1 break-words text-muted">{describeError(state.error)}</p>
          <button type="button" onClick={onRecheck} className={`${BUTTON} mt-3`}>
            <RefreshCw aria-hidden className="h-3.5 w-3.5" /> Check again
          </button>
        </Shell>
      );
    case "inactive": {
      const activating = activation.phase === "activating";
      const failed = activation.phase === "failed" ? activation.error : null;
      return (
        <Shell>
          <h2 className="text-base font-semibold text-foreground">Chat isn&apos;t active for this paper</h2>
          <p className="mt-1 text-muted">
            {state.other
              ? `Chat is currently active for ${otherTitle ? `“${otherTitle}”` : "another saved paper"}.`
              : "Chat is not active for any paper on the server right now."}
          </p>
          <p className="mt-2 text-muted">
            Activating restores this paper&apos;s saved graph and vectors and restarts the answer worker. It makes no
            model calls, but it takes a moment, and it changes the active paper for every tab that uses this server.
          </p>

          {failed && (
            <div role="alert" className="mt-3 rounded-md border border-danger/40 bg-danger/5 px-3 py-2">
              <p className="font-medium text-danger">Activation failed</p>
              <p className="mt-0.5 break-words text-muted">{failed.message}</p>
            </div>
          )}

          <div className="mt-3 flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={onActivate}
              disabled={!state.canActivate || activating}
              aria-describedby={state.blockReason ? "activate-reason" : undefined}
              className={BUTTON}
            >
              {activating ? <Loader2 aria-hidden className="h-4 w-4 animate-spin" /> : <Power aria-hidden className="h-4 w-4" />}
              {activating ? "Activating…" : failed ? "Try activating again" : "Activate chat"}
            </button>
            {activating && (
              <span className="text-xs text-muted">
                Restoring the graph; this can take a moment.
              </span>
            )}
            {state.blockReason && (
              <span id="activate-reason" className="text-xs text-warn">
                {state.blockReason}
              </span>
            )}
          </div>
        </Shell>
      );
    }
  }
}
