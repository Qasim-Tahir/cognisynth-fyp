// The summary PDF document. Imports @react-pdf/renderer at the top, so only export-pdf.tsx
// (itself loaded by `import()` on click) may import this file: the page bundle stays free
// of the PDF library. Blocks come from pdf-blocks.ts, already in the order of the page.
//
// A PDF is white paper whatever the app's theme, and react-pdf needs concrete values rather
// than CSS variables, so the colours here are CSS names, not the app's dark tokens.

import { Document, Font, Page, StyleSheet, Text, View } from "@react-pdf/renderer";

import type { PdfBlock, PdfRun } from "./pdf-blocks";

const INK = "black";

// The default breaks words with hyphens the page doesn't show ("DeepSeek-OCR" stays whole, and
// so does a formula term). Words wrap at spaces only.
Font.registerHyphenationCallback((word) => [word]);

const styles = StyleSheet.create({
  page: { paddingTop: 44, paddingBottom: 56, paddingHorizontal: 44, fontFamily: "Helvetica", color: INK, fontSize: 10 },
  h1: { fontSize: 22, fontFamily: "Helvetica-Bold", marginTop: 4, marginBottom: 12 },
  h2: { fontSize: 15, fontFamily: "Helvetica-Bold", marginTop: 18, marginBottom: 8, paddingBottom: 4, borderBottomWidth: 1, borderBottomColor: "gainsboro" },
  h3: { fontSize: 12, fontFamily: "Helvetica-Bold", marginTop: 14, marginBottom: 5 },
  h4: { fontSize: 10.5, fontFamily: "Helvetica-Bold", marginTop: 10, marginBottom: 4 },
  paragraph: { lineHeight: 1.5, marginBottom: 8 },
  item: { flexDirection: "row", marginBottom: 4 },
  marker: { width: 18, lineHeight: 1.5 },
  itemText: { flex: 1, lineHeight: 1.5 },
  quote: { lineHeight: 1.5, marginBottom: 8, paddingLeft: 10, borderLeftWidth: 2, borderLeftColor: "gray", color: "dimgray" },
  code: { fontFamily: "Courier", fontSize: 9, lineHeight: 1.4, marginBottom: 8, padding: 6, backgroundColor: "whitesmoke" },
  rule: { borderBottomWidth: 1, borderBottomColor: "gainsboro", marginVertical: 10 },
  table: { marginBottom: 10, borderTopWidth: 1, borderTopColor: "gainsboro" },
  row: { flexDirection: "row", borderBottomWidth: 1, borderBottomColor: "gainsboro" },
  cell: { flex: 1, padding: 4, lineHeight: 1.4 },
  footer: { position: "absolute", bottom: 24, left: 0, right: 0, textAlign: "center", fontSize: 8, color: "gray" },
});

const INDENT_PER_LEVEL = 14;

function fontFor(run: PdfRun, inherit?: "bold"): string {
  if (run.code) return "Courier";
  const bold = run.bold || inherit === "bold";
  if (bold && run.italic) return "Helvetica-BoldOblique";
  if (bold) return "Helvetica-Bold";
  if (run.italic) return "Helvetica-Oblique";
  return "Helvetica";
}

function Runs({ runs, bold }: { runs: PdfRun[]; bold?: boolean }) {
  return (
    <>
      {runs.map((run, i) => (
        <Text key={i} style={{ fontFamily: fontFor(run, bold ? "bold" : undefined) }}>
          {run.text}
        </Text>
      ))}
    </>
  );
}

function Block({ block }: { block: PdfBlock }) {
  switch (block.type) {
    case "heading": {
      const style = { 1: styles.h1, 2: styles.h2, 3: styles.h3, 4: styles.h4 }[block.level];
      // minPresenceAhead keeps a heading from being left alone at the foot of a page.
      return (
        <Text style={style} minPresenceAhead={48}>
          <Runs runs={block.runs} bold />
        </Text>
      );
    }
    case "paragraph":
      return (
        <Text style={styles.paragraph}>
          <Runs runs={block.runs} />
        </Text>
      );
    case "list-item":
      return (
        <View style={[styles.item, { marginLeft: block.depth * INDENT_PER_LEVEL }]} wrap={false}>
          <Text style={styles.marker}>{block.marker}</Text>
          <Text style={styles.itemText}>
            <Runs runs={block.runs} />
          </Text>
        </View>
      );
    case "quote":
      return (
        <Text style={styles.quote}>
          <Runs runs={block.runs} />
        </Text>
      );
    case "code":
      return <Text style={styles.code}>{block.text}</Text>;
    case "rule":
      return <View style={styles.rule} />;
    case "table":
      return (
        <View style={styles.table}>
          {[block.header, ...block.rows].map((row, r) => (
            <View key={r} style={styles.row} wrap={false} minPresenceAhead={r === 0 ? 40 : undefined}>
              {row.map((cell, c) => (
                <Text key={c} style={styles.cell}>
                  <Runs runs={cell} bold={r === 0} />
                </Text>
              ))}
            </View>
          ))}
        </View>
      );
  }
}

export function SummaryDocument({ blocks, title }: { blocks: PdfBlock[]; title: string }) {
  return (
    <Document title={title} creator="CogniSynth" producer="CogniSynth">
      <Page size="A4" style={styles.page}>
        {blocks.map((block, i) => (
          <Block key={i} block={block} />
        ))}
        <Text style={styles.footer} render={({ pageNumber, totalPages }) => `Page ${pageNumber} of ${totalPages}`} fixed />
      </Page>
    </Document>
  );
}
