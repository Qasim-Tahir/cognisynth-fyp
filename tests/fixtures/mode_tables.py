"""A grouped results table (DeepSeek-OCR, Table 3) run through the graph assembly with scripted extraction.

The table rows come from `deepseek_table3_modes.json` (copied from a real graph payload). The LLM
steps are scripted: what the extractor lists as entities and how it labels the columns. Everything
else (`table_relations`, `EntityResolver`, `assemble`) is the real code.
"""

from __future__ import annotations

import json
from pathlib import Path

import kg_v2
from doc_utils import TableView, table_text_chunks

TABLE3 = json.loads((Path(__file__).parent / "deepseek_table3_modes.json").read_text(encoding="utf-8"))["table"]
PROSE = "DeepSeek-OCR is evaluated on OmniDocBench with edit distance."
BASELINES = ("Nougat", "GPT4o", "MinerU2.0", "dots.ocr †200dpi")
MODES = ("Tiny", "Small", "Base", "Large", "Gundam", "Gundam-M †200dpi")


def table_view(groups: dict[str, str] | None = None, drop: tuple[str, ...] = ()) -> TableView:
    """Table 3 as a `TableView`; `groups` maps a row label to another group name, `drop` removes rows."""
    keep = [i for i, r in enumerate(TABLE3["rows"]) if r[0] not in drop]
    return TableView(
        ref="#/tables/2",
        label=TABLE3["label"],
        caption=TABLE3["caption"],
        pages=[9],
        header_paths=TABLE3["header_paths"],
        rows=[TABLE3["rows"][i] for i in keep],
        row_groups=[(groups or {}).get(TABLE3["rows"][i][0], TABLE3["row_groups"][i]) for i in keep],
    )


def table_schema(row_kind: str = "model") -> dict:
    """What the table-schema LLM call would return: Tokens is a descriptive column, the rest metrics."""
    blank = {"metric": "", "dataset": "", "setting": "", "higher_is_better": "unknown"}
    cols = [{"index": 0, "role": "label", **blank}, {"index": 1, "role": "other", **blank}]
    for j, path in enumerate(TABLE3["header_paths"][2:], start=2):
        cols.append(
            {
                "index": j,
                "role": "metric",
                "metric": "edit distance",
                "dataset": "OmniDocBench",
                "setting": " / ".join(path),
                "higher_is_better": "no",
            }
        )
    names = [r[0] for r in TABLE3["rows"]]
    return {
        "kind": "table",
        "row_kind": row_kind,
        "subject_model": "",
        "table_dataset": "OmniDocBench",
        "columns": cols,
        "entities": [{"name": n, "type": "MODEL"} for n in names]
        + [{"name": "OmniDocBench", "type": "DATASET"}, {"name": "edit distance", "type": "METRIC"}],
    }


def build_graph(
    view: TableView | None = None,
    schema: dict | None = None,
    prose: str = PROSE,
    prose_entities: tuple[str, ...] = ("DeepSeek-OCR",),
):
    """Run `assemble` on one prose chunk plus the table. Returns (entities, relations, rejected)."""
    view = view or table_view()
    schema = schema or table_schema()
    base = {"section_id": "sec_001", "section": "4 Results", "section_path": ["4 Results"], "role": "results"}
    chunks = [kg_v2.Chunk(id="chunk_00001", order=1, text=prose, type="text", pages=[9], refs=[], **base)]
    for n, (text, a, b) in enumerate(table_text_chunks(view)):
        chunks.append(
            kg_v2.Chunk(
                id=f"chunk_{2 + n:05d}",
                order=2 + n,
                text=text,
                type="table",
                pages=[9],
                refs=[],
                table_ref=view.ref,
                table_rows=[a, b],
                **base,
            )
        )
    windows = kg_v2.build_windows(chunks)
    ex = {}
    for w in windows:
        if w.kind == "text":
            ex[w.id] = {
                "kind": "text",
                "relations": [],
                "entities": [{"name": n, "type": "MODEL"} for n in prose_entities]
                + [{"name": "OmniDocBench", "type": "DATASET"}, {"name": "edit distance", "type": "METRIC"}],
            }
        else:
            ex[w.id] = schema
    full = "\n".join(c.text for c in chunks)
    return kg_v2.assemble(chunks, windows, ex, {view.ref: view}, {}, full)
