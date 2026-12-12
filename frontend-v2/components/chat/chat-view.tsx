"use client";

// The Chat page body: the selected paper and chat status, the activation panel when chat
// isn't active, one MessageList, one Composer. History is kept per run (chat-controller.ts),
// so another paper shows its own conversation. Nothing here calls POST /api/chat or
// /api/runs/activate except from a click or an Enter the user pressed.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { RequirePaper } from "@/components/ui/states";
import { usePaper } from "@/context/paper-context";
import { cn } from "@/lib/utils";

import { ActivationPanel } from "./activation-panel";
import { ClearChat } from "./clear-chat";
import { Composer } from "./composer";
import { MessageList } from "./message-list";
import { starterQuestions } from "./messages";
import { useChat } from "./use-chat";

const DOT: Record<string, string> = { active: "bg-ok", inactive: "bg-warn", unknown: "bg-danger" };

function prefersReducedMotion(): boolean {
  return typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches === true;
}

function ChatBody() {
  const { paper, library } = usePaper();
  const chat = useChat();
  const { controller, state, availability } = chat;
  const runId = state.runId ?? "";

  // Drafts are per paper, so a half-typed question never lands in another paper's box.
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const draft = drafts[runId] ?? "";
  const setDraft = useCallback((value: string) => setDrafts((all) => ({ ...all, [runId]: value })), [runId]);
  const textarea = useRef<HTMLTextAreaElement>(null);

  const starters = useMemo(() => starterQuestions(paper?.title), [paper?.title]);
  const otherTitle =
    availability.kind === "inactive" && availability.other
      ? (library.find((run) => run.run_id === availability.other?.run_id)?.title ?? null)
      : null;

  // Keep the newest message in view: jump when a paper's history first appears, glide after.
  const end = useRef<HTMLDivElement>(null);
  const shownRun = useRef<string | null>(null);
  const count = state.messages.length;
  useEffect(() => {
    if (!chat.ready) return;
    const first = shownRun.current !== state.runId;
    shownRun.current = state.runId;
    end.current?.scrollIntoView({ block: "end", behavior: first || prefersReducedMotion() ? "auto" : "smooth" });
  }, [chat.ready, state.runId, count]);

  const onSend = () => {
    if (controller.send(draft)) {
      setDraft("");
      textarea.current?.focus(); // a click on Send moved focus to the button, which now disables
    }
  };
  const afterClear = () => {
    // The Clear button disables itself on an empty chat: land on the box, or on <main> if it is disabled.
    if (textarea.current && !textarea.current.disabled) textarea.current.focus();
    else document.getElementById("main")?.focus();
  };
  const onStarter = useCallback(
    (question: string) => {
      setDraft(question);
      textarea.current?.focus();
    },
    [setDraft],
  );
  const onRetry = useCallback((id: string) => void controller.retry(id), [controller]);

  return (
    <div className="flex min-h-[60dvh] flex-col">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
        <div className="min-w-0">
          <p className="truncate text-sm font-medium text-foreground" title={paper?.title}>
            {paper?.title}
          </p>
          <p role="status" className="mt-0.5 flex items-center gap-1.5 text-xs text-muted">
            <span aria-hidden className={cn("h-2 w-2 rounded-full", DOT[availability.kind] ?? "bg-subtle")} />
            {chat.label}
          </p>
        </div>
        <ClearChat count={count} onClear={controller.clear} onCleared={afterClear} />
      </div>

      <ActivationPanel
        state={availability}
        activation={state.activation}
        otherTitle={otherTitle}
        onActivate={() => void controller.activate()}
        onRecheck={() => void controller.refreshStatus()}
      />

      <div className="flex-1">
        {chat.ready && (
          <MessageList
            messages={state.messages}
            onRetry={onRetry}
            retryBlock={chat.block}
            starters={starters}
            onStarter={onStarter}
          />
        )}
      </div>

      <div className="sticky bottom-0 z-10 bg-surface pb-2 pt-3">
        <Composer ref={textarea} value={draft} onChange={setDraft} onSend={onSend} block={chat.ready ? chat.block : "Loading this paper's conversation…"} waiting={chat.waiting} />
      </div>
      <div ref={end} />
    </div>
  );
}

export function ChatView() {
  return (
    <RequirePaper>
      <ChatBody />
    </RequirePaper>
  );
}
