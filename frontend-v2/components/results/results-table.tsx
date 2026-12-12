// One source table of reported results: its caption and page, then a row per value with the
// better direction, the best value marked, and a chip to the table chunk the value came from.

import { CitationChip } from "@/components/sources/citation-chip";
import { cn } from "@/lib/utils";

import { direction, directionLabel, rowKey, type ResultTable } from "./model";

export function ResultsTable({ table }: { table: ResultTable }) {
  return (
    <section className="overflow-hidden rounded-sm border border-border bg-surface">
      <header className="border-b border-border px-4 py-3 sm:px-5">
        <h2 className="text-base font-semibold text-accent">
          {table.name}
          {table.pages.length > 0 && (
            <span className="ml-2 text-sm font-normal text-subtle">p. {table.pages.join(", ")}</span>
          )}
        </h2>
        {table.caption && <p className="mt-1 text-xs leading-relaxed text-muted">{table.caption}</p>}
      </header>
      <div className="overflow-x-auto custom-scrollbar">
        <table className="w-full min-w-[40rem] text-left text-sm">
          <caption className="sr-only">
            Values reported in {table.name}
            {table.caption ? `: ${table.caption}` : ""}
          </caption>
          <thead className="bg-surface-2 text-xs text-subtle">
            <tr>
              <th scope="col" className="px-4 py-2 font-medium">Model</th>
              <th scope="col" className="px-4 py-2 font-medium">Metric</th>
              <th scope="col" className="px-4 py-2 font-medium">Dataset</th>
              <th scope="col" className="px-4 py-2 font-medium">Setting</th>
              <th scope="col" className="px-4 py-2 text-right font-medium">Value</th>
              <th scope="col" className="px-2 py-2 font-medium"><span className="sr-only">Source</span></th>
            </tr>
          </thead>
          <tbody>
            {table.rows.map((row) => (
              <tr key={rowKey(row)} className="border-t border-border hover:bg-surface-2">
                <td className="px-4 py-1.5 text-foreground">
                  {row.model}
                  {row.group && <span className="ml-1 text-xs text-subtle">({row.group})</span>}
                </td>
                <td className="px-4 py-1.5 text-muted">
                  {row.metric}{" "}
                  <span className="text-xs text-subtle" title={directionLabel(row.higher_is_better) || undefined}>
                    {direction(row.higher_is_better, row.metric)}
                  </span>
                </td>
                <td className="px-4 py-1.5 text-muted">{row.dataset || "—"}</td>
                <td className="max-w-xs truncate px-4 py-1.5 text-muted" title={row.setting || undefined}>
                  {row.setting || "—"}
                </td>
                <td
                  className={cn("px-4 py-1.5 text-right tabular-nums", row.best ? "font-bold text-accent" : "text-foreground")}
                  title={row.best ? "Best among models on this metric, dataset and setting" : undefined}
                >
                  {row.value}
                  {row.best && <span className="sr-only"> (best)</span>}
                </td>
                <td className="px-2 py-1.5">
                  {row.chunk && (
                    <CitationChip
                      chunkId={row.chunk}
                      label={row.page ? `p. ${row.page}` : "src"}
                      title={`Source of ${row.model} ${row.metric}: ${row.chunk}`}
                    />
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
