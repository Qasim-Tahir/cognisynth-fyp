"use client";

// Loading, empty and error states shared by every page, and `RequirePaper`, which shows
// them until a paper is ready. Pages render their content only inside RequirePaper, so
// they never build artifact URLs without a pinned run.

import Link from "next/link";
import { AlertTriangle, Inbox, Loader2, RefreshCw, WifiOff } from "lucide-react";

import { usePaper } from "@/context/paper-context";
import { ApiError, describeError } from "@/lib/api";

export function LoadingState({ label = "Loading…" }: { label?: string }) {
  return (
    <div role="status" className="flex items-center gap-2 py-8 text-sm text-muted">
      <Loader2 aria-hidden className="h-4 w-4 animate-spin" />
      {label}
    </div>
  );
}

export function EmptyState({
  title,
  children,
  action,
}: {
  title: string;
  children?: React.ReactNode;
  action?: { href: string; label: string };
}) {
  return (
    <div className="flex max-w-[60ch] flex-col items-start gap-3 py-10">
      <Inbox aria-hidden className="h-7 w-7 text-subtle" />
      <h2 className="font-serif text-2xl text-foreground">{title}</h2>
      {children && <div className="text-sm text-muted">{children}</div>}
      {action && (
        <Link
          href={action.href}
          className="rounded-md border border-accent/40 px-3 py-1.5 text-sm font-medium text-accent hover:bg-accent/10"
        >
          {action.label}
        </Link>
      )}
    </div>
  );
}

/** An error with the server's message; "unreachable" gets its own wording. */
export function ErrorState({ error, onRetry, title }: { error: unknown; onRetry?: () => void; title?: string }) {
  const unreachable = error instanceof ApiError && error.unreachable;
  const Icon = unreachable ? WifiOff : AlertTriangle;
  return (
    <div role="alert" className="flex max-w-[60ch] flex-col items-start gap-3 py-10">
      <Icon aria-hidden className="h-7 w-7 text-danger" />
      <h2 className="font-serif text-2xl text-foreground">
        {title ?? (unreachable ? "The server is unreachable" : "Something went wrong")}
      </h2>
      <p className="text-sm text-muted">{describeError(error)}</p>
      {error instanceof ApiError && error.detail && (
        <details className="w-full text-xs text-subtle">
          <summary className="cursor-pointer">Details</summary>
          <pre className="mt-2 whitespace-pre-wrap break-words">{error.detail}</pre>
        </details>
      )}
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="inline-flex items-center gap-1.5 rounded-md border border-accent/40 px-3 py-1.5 text-sm font-medium text-accent hover:bg-accent/10"
        >
          <RefreshCw aria-hidden className="h-3.5 w-3.5" /> Retry
        </button>
      )}
    </div>
  );
}

/** Renders `children` only once a paper is selected and loaded. */
export function RequirePaper({ children }: { children: React.ReactNode }) {
  const { status, error, refresh } = usePaper();
  if (status === "loading") return <LoadingState label="Loading paper…" />;
  if (status === "error") return <ErrorState error={error} onRetry={() => void refresh()} />;
  if (status === "empty")
    return (
      <EmptyState title="No paper yet" action={{ href: "/upload", label: "Upload a paper" }}>
        Process a PDF once and it stays in the library.
      </EmptyState>
    );
  return <>{children}</>;
}
