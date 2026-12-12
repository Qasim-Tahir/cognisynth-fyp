"use client";

// The summary page's actions: raw .md, PDF and a link to Presentations. The PDF library is
// loaded by `import()` on click, and the document is built once per click from the text
// that was on screen when it was clicked.

import { useState } from "react";
import Link from "next/link";
import { FileDown, FileText, Loader2, Presentation } from "lucide-react";

import { usePaper } from "@/context/paper-context";
import { describeError } from "@/lib/api";
import { downloadBlob, downloadText } from "@/lib/download";
import { paperFilename } from "@/lib/filenames";

const BUTTON =
  "inline-flex items-center justify-center gap-2 rounded-md border border-border bg-surface-2 px-3 py-2 text-sm font-medium text-foreground transition-colors hover:border-accent/50 hover:text-accent disabled:cursor-not-allowed disabled:opacity-60";

export function SummaryActions() {
  const { status, paper, summary } = usePaper();
  const [building, setBuilding] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (status !== "ready") return null;
  // The same rule as the page's empty state: a run that saved no summary has nothing to export.
  const hasSummary = paper?.capabilities?.summary !== false && summary.trim().length > 0;

  const downloadMarkdown = () => {
    setError(null);
    downloadText(summary, paperFilename(paper, "summary", "md"), "text/markdown;charset=utf-8");
  };

  const downloadPdf = async () => {
    // Snapshot what is on screen now: a paper switch while the PDF builds must not mix runs.
    const text = summary;
    const filename = paperFilename(paper, "summary", "pdf");
    const title = paper?.title || "Paper summary";
    setError(null);
    setBuilding(true);
    try {
      const { buildSummaryPdf } = await import("./export-pdf");
      downloadBlob(await buildSummaryPdf(text, title), filename);
    } catch (e) {
      setError(`Could not build the PDF: ${describeError(e)}`);
    } finally {
      setBuilding(false);
    }
  };

  return (
    <>
      <button type="button" className={BUTTON} onClick={downloadMarkdown} disabled={!hasSummary}>
        <FileText aria-hidden className="h-4 w-4" /> Markdown
      </button>
      <button type="button" className={BUTTON} onClick={() => void downloadPdf()} disabled={!hasSummary || building}>
        {building ? <Loader2 aria-hidden className="h-4 w-4 animate-spin" /> : <FileDown aria-hidden className="h-4 w-4" />}
        {building ? "Building PDF…" : "PDF"}
      </button>
      <Link href="/presentations" className={BUTTON}>
        <Presentation aria-hidden className="h-4 w-4" /> Slides
      </Link>
      {error && (
        <p role="alert" className="basis-full text-sm text-danger">
          {error}
        </p>
      )}
    </>
  );
}
