"use client";

// The conversation: one list of MessageItems in a polite live region (a new answer is
// announced; the existing ones are not re-read). Empty, it explains how chat works and
// offers starter questions that fill the composer but never send.

import { MessageSquareText } from "lucide-react";

import { MessageItem } from "./message-item";
import type { ChatMessage } from "./messages";

export function MessageList({
  messages,
  onRetry,
  retryBlock,
  starters,
  onStarter,
}: {
  messages: ChatMessage[];
  onRetry: (id: string) => void;
  retryBlock: string | null;
  starters: string[];
  onStarter: (question: string) => void;
}) {
  return (
    <div role="log" aria-live="polite" aria-relevant="additions" aria-label="Conversation" className="min-h-40">
      {messages.length === 0 ? (
        <div className="flex flex-col items-start gap-4 py-8">
          <MessageSquareText aria-hidden className="h-7 w-7 text-subtle" />
          <div>
            <h2 className="font-serif text-2xl text-foreground">Ask about this paper</h2>
            <p className="mt-1 max-w-[68ch] text-sm text-muted">
              Follow-up questions can use the four most recent answered turns for this paper. Answers are checked
              against paper evidence. Include the model or dataset name when changing topics.
            </p>
          </div>
          <ul className="grid w-full gap-2 xl:grid-cols-2" aria-label="Starter questions">
            {starters.map((question) => (
              <li key={question}>
                <button
                  type="button"
                  onClick={() => onStarter(question)}
                  className="h-full w-full rounded-sm border border-border bg-surface px-3 py-2 text-left text-sm text-foreground hover:border-accent/50 hover:bg-surface-2"
                >
                  {question}
                </button>
              </li>
            ))}
          </ul>
        </div>
      ) : (
        <ol className="space-y-4">
          {messages.map((message) => (
            <MessageItem key={message.id} message={message} onRetry={onRetry} retryBlock={retryBlock} />
          ))}
        </ol>
      )}
    </div>
  );
}
