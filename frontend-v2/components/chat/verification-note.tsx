// The note under an answer: supported / partly verified / sentences not supported by their
// cited source. Ported from frontend/components/cognisynth/sources.tsx with tokens in place of
// the green and amber hex; which note to show is decided in verification.ts (tested).

import { AlertTriangle, ShieldCheck, ShieldQuestion } from "lucide-react";

import type { ChatMessage, UncheckedClaim } from "./messages";
import { clip, plural, verificationView } from "./verification";

function UncheckedList({ items }: { items: UncheckedClaim[] }) {
  if (!items.length) return null;
  return (
    <details className="mt-1 text-muted">
      <summary className="cursor-pointer select-none">{plural(items.length, "sentence")} not checked against a source</summary>
      <ul className="mt-1 list-disc space-y-1 pl-4">
        {items.map((u, i) => (
          <li key={i}>
            “{clip(u.claim)}” {u.reason && <span className="text-subtle">({u.reason})</span>}
          </li>
        ))}
      </ul>
    </details>
  );
}

export function VerificationNote({ message }: { message: Pick<ChatMessage, "verified" | "flags" | "unchecked" | "checks" | "completion"> }) {
  return <>
    {message.completion?.complete === false && (
      <p role="status" className="mt-3 text-xs text-warn">Partial answer: the model reached its output limit. Source checks apply only to the text shown.</p>
    )}
    {message.completion?.complete === null && (
      <p className="mt-3 text-xs text-muted">Answer completeness was not confirmed.</p>
    )}
    <ClaimVerificationNote message={message} />
  </>;
}

function ClaimVerificationNote({ message }: { message: Pick<ChatMessage, "verified" | "flags" | "unchecked" | "checks"> }) {
  const view = verificationView(message);
  switch (view.kind) {
    case "none":
      return null;
    case "supported":
      return (
        <div className="mt-3 flex items-start gap-1.5 text-xs text-ok">
          <ShieldCheck aria-hidden className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          <span>{view.text}</span>
        </div>
      );
    case "partial":
      return (
        <div className="mt-3 text-xs text-muted">
          <div className="flex items-start gap-1.5">
            <ShieldQuestion aria-hidden className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            <span>{view.text}</span>
          </div>
          <UncheckedList items={view.unchecked} />
        </div>
      );
    case "flagged":
      return (
        <div className="mt-3 rounded-md border border-warn/30 bg-warn/5 px-3 py-2 text-xs text-foreground">
          <div className="mb-1 flex items-start gap-1.5 font-semibold text-warn">
            <AlertTriangle aria-hidden className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            <span>{view.text}</span>
          </div>
          <ul className="list-disc space-y-1 pl-4 text-muted">
            {view.flags.map((f, i) => (
              <li key={i}>
                “{clip(f.claim)}”{f.reason && <span className="text-subtle"> ({f.reason})</span>}
              </li>
            ))}
          </ul>
          <UncheckedList items={view.unchecked} />
        </div>
      );
  }
}
