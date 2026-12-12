"use client";

import { FileText } from "lucide-react";

import { usePaper } from "@/context/paper-context";
import { downloadText } from "@/lib/download";
import { paperFilename } from "@/lib/filenames";

export function ManuscriptActions() {
  const { status, paper, markdown } = usePaper();
  if (status !== "ready" || paper?.capabilities?.manuscript === false || !markdown.trim()) return null;
  return (
    <button
      type="button"
      onClick={() => downloadText(markdown, paperFilename(paper, "manuscript", "md"), "text/markdown;charset=utf-8")}
      className="inline-flex items-center justify-center gap-2 rounded-md border border-border bg-surface-2 px-3 py-2 text-sm font-medium text-foreground transition-colors hover:border-accent/50 hover:text-accent"
    >
      <FileText aria-hidden className="h-4 w-4" /> Markdown
    </button>
  );
}
