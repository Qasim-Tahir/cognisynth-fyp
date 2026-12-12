"use client";

// The question box. Enter sends, Shift+Enter inserts a newline (and Enter during IME
// composition is left alone). Disabled while an answer is awaited, while a pipeline runs and
// while chat isn't active; the reason is always shown, never just a greyed-out box.

import { forwardRef, useEffect, useRef } from "react";
import { SendHorizontal } from "lucide-react";

const MAX_HEIGHT_PX = 200;
export const MAX_LENGTH = 2000;

export const Composer = forwardRef<
  HTMLTextAreaElement,
  {
    value: string;
    onChange: (value: string) => void;
    onSend: () => void;
    /** Why the box can't send, or null. */
    block: string | null;
    /** An answer is awaited: the box turns read-only (not disabled), so it keeps focus. */
    waiting: boolean;
  }
>(function Composer({ value, onChange, onSend, block, waiting }, forwardedRef) {
  const local = useRef<HTMLTextAreaElement | null>(null);
  const disabled = block !== null;

  // Grow with the text up to a cap, then scroll.
  useEffect(() => {
    const el = local.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, MAX_HEIGHT_PX)}px`;
  }, [value]);

  return (
    <form
      onSubmit={(event) => {
        event.preventDefault();
        if (!disabled) onSend();
      }}
    >
      <div className="flex items-end gap-2 rounded-sm border border-border bg-surface p-2 focus-within:border-accent/60">
        <textarea
          ref={(el) => {
            local.current = el;
            if (typeof forwardedRef === "function") forwardedRef(el);
            else if (forwardedRef) forwardedRef.current = el;
          }}
          value={value}
          onChange={(event) => onChange(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault();
              if (!disabled && value.trim()) onSend();
            }
          }}
          disabled={disabled && !waiting}
          readOnly={waiting}
          aria-disabled={disabled}
          rows={1}
          maxLength={MAX_LENGTH}
          aria-label="Your question"
          aria-describedby="composer-hint"
          placeholder="Ask about this paper…"
          className="custom-scrollbar min-h-9 flex-1 resize-none bg-transparent px-2 py-1.5 text-sm text-foreground placeholder:text-subtle focus-visible:outline-none disabled:cursor-not-allowed disabled:opacity-60 read-only:opacity-60"
        />
        <button
          type="submit"
          disabled={disabled || !value.trim()}
          aria-label="Send question"
          className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-sm bg-accent text-accent-foreground hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40"
        >
          <SendHorizontal aria-hidden className="h-4 w-4" />
        </button>
      </div>
      <p id="composer-hint" className="mt-1.5 px-1 text-xs text-subtle">
        {block ?? "Enter sends, Shift+Enter adds a line. Each question is answered on its own."}
      </p>
    </form>
  );
});
