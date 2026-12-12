"use client";

import { EvidenceCards } from "@/components/results/evidence-cards";

// One message: the only place a user question or an assistant answer is drawn (the old app
// had two copies of this JSX). Answers go through PaperMarkdown's chat variant, so citation
// chips, tables and math render as in the summary.

import { memo } from "react";
import { AlertTriangle, Loader2, RefreshCw, WifiOff } from "lucide-react";

import { PaperMarkdown } from "@/components/markdown/paper-markdown";
import { cn } from "@/lib/utils";

import { SEND_ERROR_TITLES, type ChatMessage } from "./messages";
import { VerificationNote } from "./verification-note";

function time(iso: string): string {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? "" : date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function FailedNote({ message, onRetry, retryBlock }: { message: ChatMessage; onRetry: () => void; retryBlock: string | null }) {
  const error = message.error;
  const Icon = error?.kind === "unreachable" ? WifiOff : AlertTriangle;
  return (
    <div className="mt-2 max-w-full rounded-md border border-danger/40 bg-danger/5 px-3 py-2 text-sm">
      <p className="flex items-start gap-2 font-medium text-danger">
        <Icon aria-hidden className="mt-0.5 h-4 w-4 shrink-0" />
        {error ? SEND_ERROR_TITLES[error.kind] : "The question was not answered"}
      </p>
      {error && <p className="mt-1 break-words text-muted">{error.message}</p>}
      <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1">
        <button
          type="button"
          onClick={onRetry}
          disabled={retryBlock !== null}
          className="inline-flex items-center gap-1.5 rounded-md border border-accent/40 px-2.5 py-1 text-xs font-medium text-accent hover:bg-accent/10 disabled:cursor-not-allowed disabled:opacity-50 disabled:hover:bg-transparent"
        >
          <RefreshCw aria-hidden className="h-3.5 w-3.5" /> Retry this question
        </button>
        {retryBlock && <span className="text-xs text-subtle">{retryBlock}</span>}
      </div>
    </div>
  );
}

function MessageItemImpl({
  message,
  onRetry,
  retryBlock,
}: {
  message: ChatMessage;
  onRetry: (id: string) => void;
  /** Why Retry is unavailable right now (chat not active, another question running), or null. */
  retryBlock: string | null;
}) {
  if (message.role === "user") {
    return (
      <li className="flex flex-col items-end">
        <div className="max-w-[92%] rounded-sm border border-accent/30 bg-accent/10 px-4 py-2.5 text-sm text-foreground sm:max-w-[min(80%,48rem)]">
          <p className="whitespace-pre-wrap break-words">{message.content}</p>
        </div>
        {message.status === "pending" && (
          <p className="mt-1 flex items-center gap-1.5 text-xs text-muted">
            <Loader2 aria-hidden className="h-3.5 w-3.5 animate-spin" /> Searching the paper and checking the answer…
          </p>
        )}
        {message.status === "failed" && (
          <div className="w-full max-w-[92%] sm:max-w-[min(80%,48rem)]">
            <FailedNote message={message} onRetry={() => onRetry(message.id)} retryBlock={retryBlock} />
          </div>
        )}
      </li>
    );
  }

  return (
    <li className="flex flex-col items-start">
      <div className={cn("w-full max-w-full rounded-sm border border-border bg-surface px-4 py-3 text-sm text-foreground sm:max-w-[min(90%,56rem)]")}>
        <PaperMarkdown markdown={message.content} variant="chat" />
        <VerificationNote message={message} />
        <EvidenceCards facts={message.results ?? []} />
      </div>
      <p className="mt-1 px-1 text-xs text-subtle">
        {[message.model, time(message.timestamp)].filter(Boolean).join(" · ")}
      </p>
    </li>
  );
}

export const MessageItem = memo(MessageItemImpl);
