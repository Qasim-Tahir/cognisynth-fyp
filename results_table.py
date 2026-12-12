"""
results_table.py — the paper's reported results, exported from the knowledge graph.

kg_v2.py turns every result table into typed SCORED_ON edges
(model → metric, with value, dataset, setting, higher_is_better, source table, page
and chunk). Values are copied from the table cells by code, never generated. This
module reads those edges back and renders them as one long-format table per source
table: Model | Metric | Dataset | Setting | Value, with the best value of each
comparison marked.

Input is scratch/v2/<stem>.graph.json, the payload kg_v2 writes before it touches
Neo4j, so the export works offline and always matches the last graph build. Number parsing,
ranking, best-value marking and conflict flags live in results_core.py, shared with the
Neo4j-backed consumers; the old private names are kept here as aliases.

Usage
    python results_table.py                       # latest graph build, Markdown
    python results_table.py --stem deepseek --format latex
    python results_table.py --format csv > results.csv
    python results_table.py --graph-json outputs/run/artifacts/deepseek.graph.json --format json

Design notes: docs/design/results_table.md.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from doc_utils import numeric_tokens
from results_core import (
    HIDDEN_ROW_FIELDS,
    TEXT_GROUP,
    ResultRow,
    flag_conflicts,
    mark_best,
    parse_number,
    rank_key,
    row_from_edge,
    sort_key,
)

OUT_DIR_DEFAULT = Path("scratch/v2")  # where richy_v2 / kg_v2 write
FORMATS = ("json", "csv", "md", "latex")


@dataclass
class ResultTable:
    name: str  # "Table 2", or TEXT_GROUP
    caption: str = ""
    pages: list[int] = field(default_factory=list)
    rows: list[ResultRow] = field(default_factory=list)


# ─────────────────────────────────────────────
# INPUT
# ─────────────────────────────────────────────
def find_graph_json(stem: str | None = None, out_dir: Path = OUT_DIR_DEFAULT) -> Path:
    """scratch/v2/<stem>.graph.json, or the most recently written one when no stem is given."""
    if stem:
        path = out_dir / f"{stem}.graph.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found — run kg_v2.py on that paper first")
        return path
    candidates = sorted(out_dir.glob("*.graph.json"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"no *.graph.json in {out_dir} — run kg_v2.py first")
    return candidates[-1]


def table_captions(graph_path: Path, stem: str) -> dict[str, dict]:
    """Table label → {caption, pages} from richy_v2's <stem>.tables.json, if it is next to the graph."""
    path = graph_path.with_name(f"{stem}.tables.json")
    if not path.exists():
        return {}
    out = {}
    for t in json.loads(path.read_text(encoding="utf-8")).values():
        if t.get("label"):
            out[t["label"]] = {"caption": t.get("caption", ""), "pages": t.get("pages", [])}
    return out


# Names from before results_core existed; kept so imports and tests keep working.
_number = parse_number
_rank_key = rank_key
_mark_best = mark_best


def build_tables(graph: dict, captions: dict[str, dict] | None = None) -> list[ResultTable]:
    """SCORED_ON relations → one ResultTable per source table (text-sourced scores last)."""
    captions = captions or {}
    latest: dict[tuple, ResultRow] = {}
    for r in graph.get("relations", []):
        if r.get("type") != "SCORED_ON" or not str(r.get("value", "")).strip():
            continue
        row = row_from_edge(r)
        # Neo4j MERGEs SCORED_ON per (model, metric, dataset, setting) and the last SET wins;
        # keep the same row here so the export matches the graph. The values of the rows it
        # replaces stay on `values`, so a disagreement is flagged instead of vanishing.
        key = (row.table, row.model, row.metric, row.dataset, row.setting)
        if key in latest:
            row.values = list(dict.fromkeys([*latest[key].values, *row.values]))
        latest[key] = row
    flag_conflicts(list(latest.values()))

    tables: dict[str, ResultTable] = {}
    for row in latest.values():
        name = row.table or TEXT_GROUP
        if name not in tables:
            meta = captions.get(name, {})
            tables[name] = ResultTable(name=name, caption=meta.get("caption", ""), pages=list(meta.get("pages", [])))
        tables[name].rows.append(row)

    for t in tables.values():
        if not t.pages:
            t.pages = sorted({r.page for r in t.rows if r.page is not None})
        mark_best(t.rows)
        t.rows.sort(key=sort_key)

    def table_order(t: ResultTable) -> tuple:
        nums = numeric_tokens(t.name)
        return (t.name == TEXT_GROUP, int(nums[0]) if nums else 10_000, t.name)

    return sorted(tables.values(), key=table_order)


# ─────────────────────────────────────────────
# OUTPUT
# ─────────────────────────────────────────────
COLUMNS = ("model", "metric", "dataset", "setting", "value")


def _table_dict(t: ResultTable) -> dict:
    """asdict without the results_core bookkeeping fields (table, values, conflicts): the JSON,
    and the Results page that reads it, stay as they were. Conflicts are in the Python API."""
    d = asdict(t)
    for row in d["rows"]:
        for name in HIDDEN_ROW_FIELDS:
            row.pop(name, None)
    return d


def to_json(tables: list[ResultTable], title: str = "") -> str:
    return json.dumps(
        {"paper": title, "count": sum(len(t.rows) for t in tables), "tables": [_table_dict(t) for t in tables]},
        ensure_ascii=False,
        indent=1,
    )


def to_csv(tables: list[ResultTable]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["table", *COLUMNS, "best", "higher_is_better", "group", "page", "chunk"])
    for t in tables:
        for r in t.rows:
            w.writerow(
                [
                    t.name,
                    r.model,
                    r.metric,
                    r.dataset,
                    r.setting,
                    r.value,
                    "yes" if r.best else "",
                    r.higher_is_better,
                    r.group,
                    r.page if r.page is not None else "",
                    r.chunk,
                ]
            )
    return buf.getvalue()


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def to_markdown(tables: list[ResultTable], title: str = "") -> str:
    out = [
        f"# Reported results{': ' + title if title else ''}",
        "",
        "Values are copied from the paper's tables by kg_v2. **Bold** marks the best value among "
        "models compared on the same metric, dataset and setting.",
        "",
    ]
    for t in tables:
        pages = f" (p. {', '.join(map(str, t.pages))})" if t.pages else ""
        out += [f"## {t.name}{pages}", ""]
        if t.caption:
            out += [f"*{_md_cell(t.caption)}*", ""]
        out += ["| Model | Metric | Dataset | Setting | Value |", "|---|---|---|---|---|"]
        for r in t.rows:
            value = f"**{_md_cell(r.value)}**" if r.best else _md_cell(r.value)
            out.append(
                f"| {_md_cell(r.model)} | {_md_cell(r.metric)} | {_md_cell(r.dataset)} | "
                f"{_md_cell(r.setting)} | {value} |"
            )
        out.append("")
    return "\n".join(out)


_LATEX_SPECIAL = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "±": r"$\pm$",
    "×": r"$\times$",
    "↑": r"$\uparrow$",
    "↓": r"$\downarrow$",
}


def latex_escape(text: str) -> str:
    return "".join(_LATEX_SPECIAL.get(ch, ch) for ch in text)


def to_latex(tables: list[ResultTable], title: str = "") -> str:
    out = [
        f"% Reported results{': ' + title if title else ''} (CogniSynth results_table.py)",
        "% Needs \\usepackage{booktabs}. \\textbf marks the best value per comparison.",
        "",
    ]
    for t in tables:
        out += [
            r"\begin{table}[ht]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{lllll}",
            r"\toprule",
            r"Model & Metric & Dataset & Setting & Value \\",
            r"\midrule",
        ]
        for r in t.rows:
            value = latex_escape(r.value)
            if r.best:
                value = rf"\textbf{{{value}}}"
            out.append(
                " & ".join(latex_escape(x) for x in (r.model, r.metric, r.dataset, r.setting)) + f" & {value} \\\\"
            )
        caption = t.caption or t.name
        out += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{latex_escape(caption)}}}", r"\end{table}", ""]
    return "\n".join(out)


def render(tables: list[ResultTable], fmt: str, title: str = "") -> str:
    if fmt == "json":
        return to_json(tables, title)
    if fmt == "csv":
        return to_csv(tables)
    if fmt == "md":
        return to_markdown(tables, title)
    if fmt == "latex":
        return to_latex(tables, title)
    raise ValueError(f"unknown format {fmt!r}; choose from {FORMATS}")


def load(graph_path: Path) -> tuple[list[ResultTable], str]:
    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    stem = graph.get("stem") or graph_path.name.removesuffix(".graph.json")
    return build_tables(graph, table_captions(graph_path, stem)), graph.get("title", "")


def main() -> None:
    ap = argparse.ArgumentParser(description="Export the paper's reported results from the knowledge graph")
    ap.add_argument("--stem", default=None, help="paper stem (default: the latest kg_v2 build)")
    ap.add_argument("--graph-json", default=None, help="explicit path to a <stem>.graph.json")
    ap.add_argument("--out-dir", default=str(OUT_DIR_DEFAULT))
    ap.add_argument("--format", choices=FORMATS, default="md")
    args = ap.parse_args()

    path = Path(args.graph_json) if args.graph_json else find_graph_json(args.stem, Path(args.out_dir))
    tables, title = load(path)
    sys.stdout.write(render(tables, args.format, title))


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:
        sys.exit(f"❌ {e}")
