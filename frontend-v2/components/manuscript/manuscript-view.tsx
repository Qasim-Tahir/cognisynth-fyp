"use client";

// The parsed paper through PaperMarkdown, beside a sticky table of contents built from its
// headings (ContentsLayout). When the run saved no manuscript, an empty state says so.

import { useState } from "react";

import { PaperMarkdown, type HeadingEntry } from "@/components/markdown/paper-markdown";
import { EmptyState } from "@/components/ui/states";
import { usePaper } from "@/context/paper-context";

import { ContentsLayout } from "./contents-layout";

export function ManuscriptView() {
  const { paper, markdown } = usePaper();
  // `setHeadings` is stable, so PaperMarkdown's effect runs only when the text changes.
  const [headings, setHeadings] = useState<HeadingEntry[]>([]);

  if (paper?.capabilities?.manuscript === false || !markdown.trim()) {
    return (
      <EmptyState title="No manuscript saved for this run">
        The parsed text of the paper was not kept for this run, so there is nothing to read here. The summary, figures and graph
        are still available.
      </EmptyState>
    );
  }

  return (
    <ContentsLayout headings={headings} id="manuscript">
      <PaperMarkdown markdown={markdown} variant="manuscript" onHeadings={setHeadings} />
    </ContentsLayout>
  );
}
