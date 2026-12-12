"use client";

// "Clear chat" with an inline confirmation (no window.confirm): the first click swaps the
// button for "Delete this conversation? Clear / Keep". Escape or Keep cancels.

import { useEffect, useRef, useState } from "react";
import { Trash2 } from "lucide-react";

const OUTLINE =
  "rounded-md border border-border px-2.5 py-1 text-xs font-medium text-foreground hover:bg-surface-2";

export function ClearChat({
  count,
  onClear,
  onCleared,
}: {
  count: number;
  onClear: () => void;
  /** Runs after a confirmed clear (the page moves focus on, since this button disables itself). */
  onCleared: () => void;
}) {
  const [confirming, setConfirming] = useState(false);
  const keep = useRef<HTMLButtonElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const restoreFocus = useRef(false);

  // An empty conversation has nothing to confirm; drop a stale confirmation.
  const active = confirming && count > 0;

  useEffect(() => {
    if (active) keep.current?.focus();
    else if (restoreFocus.current) {
      restoreFocus.current = false;
      trigger.current?.focus(); // Keep or Escape: back to the button that opened the question
    }
  }, [active]);

  const cancel = () => {
    restoreFocus.current = true;
    setConfirming(false);
  };

  if (!active) {
    return (
      <button
        ref={trigger}
        type="button"
        onClick={() => setConfirming(true)}
        disabled={count === 0}
        className="inline-flex items-center gap-1.5 rounded-md border border-border px-2.5 py-1 text-xs font-medium text-foreground hover:bg-surface-2 disabled:cursor-not-allowed disabled:opacity-50 disabled:hover:bg-transparent"
      >
        <Trash2 aria-hidden className="h-3.5 w-3.5" /> Clear chat
      </button>
    );
  }
  return (
    <div
      role="group"
      aria-label="Confirm clearing the chat"
      onKeyDown={(event) => event.key === "Escape" && cancel()}
      className="flex flex-wrap items-center gap-2 text-xs"
    >
      <span className="text-muted">Delete this paper&apos;s conversation?</span>
      <button
        type="button"
        onClick={() => {
          setConfirming(false);
          onClear();
          onCleared();
        }}
        className="rounded-md border border-danger/50 px-2.5 py-1 font-medium text-danger hover:bg-danger/10"
      >
        Clear
      </button>
      <button ref={keep} type="button" onClick={cancel} className={OUTLINE}>
        Keep
      </button>
    </div>
  );
}
