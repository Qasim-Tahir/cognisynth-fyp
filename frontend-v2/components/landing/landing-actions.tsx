"use client";

// The landing page's two buttons. "Open the workspace" goes to the summary once a paper is
// ready and to the upload page before that.

import Link from "next/link";

import { usePaper } from "@/context/paper-context";

export function LandingActions() {
  const { status, paper } = usePaper();
  const ready = status === "ready" && paper;
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-3">
        <Link
          href={ready ? "/summary" : "/upload"}
          className="inline-flex items-center rounded-sm bg-accent px-5 py-2.5 text-[15px] font-bold text-accent-foreground hover:bg-foreground"
        >
          {ready ? "Open the summary" : "Open the workspace"}
        </Link>
        <Link
          href="/upload"
          className="inline-flex items-center rounded-sm border border-foreground px-5 py-2.5 text-[15px] font-bold text-foreground hover:bg-background"
        >
          Upload a paper
        </Link>
      </div>
      {ready && (
        <p className="text-sm text-subtle">
          Selected paper: <span className="font-serif text-[15px] text-muted">{paper.title}</span>
        </p>
      )}
    </div>
  );
}
