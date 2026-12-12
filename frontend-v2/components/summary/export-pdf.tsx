// Builds the summary PDF. The page loads this module with `import()` when the user clicks
// "PDF", so @react-pdf/renderer (large) is not part of the page bundle.

import { pdf } from "@react-pdf/renderer";

import { summaryToPdfBlocks } from "./pdf-blocks";
import { SummaryDocument } from "./summary-pdf";

/** One document per call, built from the markdown as it is now (the same text the page shows). */
export async function buildSummaryPdf(markdown: string, title: string): Promise<Blob> {
  return pdf(<SummaryDocument blocks={summaryToPdfBlocks(markdown)} title={title} />).toBlob();
}
