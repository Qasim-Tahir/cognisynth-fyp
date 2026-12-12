"use client";
import { useEffect, useRef, useState } from "react";
import { usePaper } from "@/context/paper-context";
import { describeError, StaleRunError } from "@/lib/api";
import { parseInspection, type InspectRow, type PairComparison } from "./evidence";
import { ResultSources } from "./evidence-cards";

const field = "mt-1 w-full min-w-0 rounded-md border border-border bg-surface px-2 py-2 text-sm text-foreground [&>option]:bg-surface [&>option]:text-foreground";
// A native select popup is as wide as its longest option and can run off the screen, so labels stay short.
const optionLabel = (r: InspectRow) => {
  const label = [r.model, r.value, r.metric, r.dataset, r.setting].filter(Boolean).join(" · ");
  return label.length > 70 ? `${label.slice(0, 69)}…` : label;
};
export function CompareControl() {
  const { fetchRun } = usePaper();
  const [rows, setRows] = useState<InspectRow[]>([]);
  const [left, setLeft] = useState("");
  const [right, setRight] = useState("");
  const [mode, setMode] = useState("comparison");
  const [changed, setChanged] = useState("model");
  const [result, setResult] = useState<PairComparison | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [reload, setReload] = useState(0);
  const serial = useRef(0);
  useEffect(() => {
    let alive = true;
    fetchRun<unknown>("/api/results-inspect").then(raw => {
      if (!alive) return;
      const data = parseInspection(raw);
      if (!data) throw new Error("The server did not return reported values.");
      setRows(data.rows); setError(null);
    }).catch(e => { if (alive && !(e instanceof StaleRunError)) setError(describeError(e)); });
    const sequence = serial;
    return () => { alive = false; sequence.current++; };
  }, [fetchRun, reload]);
  const reset = () => { serial.current++; setResult(null); setBusy(false); setError(null); };
  const compare = async () => {
    const request = ++serial.current;
    setBusy(true); setError(null); setResult(null);
    try {
      const q = new URLSearchParams({ left, right, mode, changed });
      const data = parseInspection(await fetchRun<unknown>(`/api/results-inspect?${q}`));
      if (!data?.comparison) throw new Error("The server did not return a comparison.");
      if (request === serial.current) setResult(data.comparison);
    } catch (e) { if (request === serial.current && !(e instanceof StaleRunError)) setError(describeError(e)); }
    finally { if (request === serial.current) setBusy(false); }
  };
  const selected = [left, right].map(id => rows.find(r => String(r.id) === id));
  return <section className="rounded-sm border border-border bg-surface px-4 py-4 sm:px-5">
    <h2 className="text-base font-semibold">Compare two reported values</h2>
    <p className="mt-1 text-sm text-muted">Choose a reference and a second row. The change is second minus reference, computed from the paper’s recorded values.</p>
    <div className="mt-4 grid gap-3 sm:grid-cols-2">{[left, right].map((value, index) => <label key={index} className="min-w-0 text-sm font-medium">
      {index === 0 ? "Reference row" : "Second row"}
      <select className={field} value={value} onChange={e => { reset(); (index === 0 ? setLeft : setRight)(e.target.value); }}>
        <option value="">Choose a row</option>
        {rows.map(r => <option key={r.id} value={r.id}>{optionLabel(r)}</option>)}
      </select>
    </label>)}</div>
    <div className="mt-3 flex flex-wrap items-end gap-3">
      <label className="text-sm font-medium">Purpose<select className={field} value={mode} onChange={e => { reset(); setMode(e.target.value); }}>
        <option value="comparison">Compare matching conditions</option><option value="ablation">Inspect one deliberate change</option>
      </select></label>
      {mode === "ablation" && <label className="text-sm font-medium">Changed condition<select className={field} value={changed} onChange={e => { reset(); setChanged(e.target.value); }}>
        <option value="model">Model or component variant</option><option value="setting">One setting</option>
      </select></label>}
      <button type="button" onClick={() => void compare()} disabled={!left || !right || left === right || busy}
        className="rounded-md border border-accent/40 px-3 py-2 text-sm font-medium text-accent hover:bg-accent/10 disabled:cursor-not-allowed disabled:opacity-50">
        {busy ? "Comparing…" : "Compare values"}
      </button>
    </div>
    {selected.some(Boolean) && <div className="mt-4 grid gap-3 sm:grid-cols-2">{selected.map((r, i) => r && <article key={i} className="min-w-0 border-t border-border pt-3">
      <p className="text-sm font-medium">{r.model}: <span className="tabular-nums">{r.value}</span></p>
      <p className="mt-1 break-words text-xs text-muted">{[r.metric, r.dataset, r.setting].filter(Boolean).join(" · ")}</p>
      {r.conflicts.map(c => <p key={c} className="mt-1 text-xs text-danger">{c}</p>)}<ResultSources chunks={r.source_chunks} />
    </article>)}</div>}
    {error && <p role="alert" className="mt-3 text-sm text-danger">{error} <button type="button" className="underline" onClick={() => setReload(n => n + 1)}>Reload values</button></p>}
    {result && <div role="status" className="mt-4 border-t border-border pt-3 text-sm">
      {!result.compatible ? <p className="text-muted">{result.reason}</p> : <>
        {result.changed_condition && <p className="mb-2 text-muted">{result.changed_condition}</p>}
        <p className="tabular-nums">Absolute change: {result.absolute_text} {result.absolute_unit}.</p>
        <p className="mt-1 tabular-nums">Relative change: {result.relative_text ?? "not defined for a zero reference or opposite signs"}.</p>
        <p className="mt-1 text-muted">{result.direction ? `${result.direction === "higher" ? "Higher" : "Lower"} is better. The second value is ${result.effect}.` : "The metric direction is unknown or mixed; no winner is assigned."}</p>
      </>}
    </div>}
  </section>;
}
