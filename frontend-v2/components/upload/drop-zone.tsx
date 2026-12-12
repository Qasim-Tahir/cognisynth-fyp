"use client";

// The PDF drop zone. It is one labelled button: Enter or Space (or a click) opens the
// file picker, and a dropped file goes to the same handler. It never validates: the
// workspace decides what a rejected file says.

import { useRef, useState } from "react";
import { UploadCloud } from "lucide-react";

import { cn } from "@/lib/utils";

export function DropZone({ onFile, disabled = false }: { onFile: (file: File) => void; disabled?: boolean }) {
  const input = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  const pick = (files: FileList | null | undefined) => {
    const file = files?.[0];
    if (file) onFile(file);
  };

  return (
    <div>
      <button
        type="button"
        disabled={disabled}
        onClick={() => input.current?.click()}
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          pick(event.dataTransfer.files);
        }}
        className={cn(
          "flex w-full flex-col items-center gap-3 rounded-sm border-2 border-dashed px-6 py-12 text-center transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-60",
          dragging ? "border-accent bg-accent/10" : "border-border bg-surface hover:border-accent/50 hover:bg-surface-2",
        )}
      >
        <UploadCloud aria-hidden className={cn("h-10 w-10", dragging ? "text-accent" : "text-subtle")} />
        <span className="text-base font-medium text-foreground">Choose a PDF, or drop it here</span>
        <span className="text-sm text-muted">One research paper in PDF format.</span>
      </button>
      <input
        ref={input}
        type="file"
        accept="application/pdf,.pdf"
        tabIndex={-1}
        aria-hidden
        className="sr-only"
        onChange={(event) => {
          pick(event.target.files);
          event.target.value = ""; // choosing the same file again must fire onChange
        }}
      />
    </div>
  );
}
