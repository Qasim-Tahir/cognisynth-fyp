"""Run-bound result inspection and bounded two-row comparisons, without inference."""

from __future__ import annotations

import argparse
import json
import math

from qa_routes import ablation_change, comparison_fact, row_dict
from results_compat import pair_compatibility, result_unit
from results_core import ResultRow
from results_table import load


def inspect_rows(rows: list[ResultRow]) -> list[dict]:
    return [
        {
            "id": i,
            **row_dict(r),
            "number": r.number if r.number is not None and math.isfinite(r.number) else None,
            "source_chunks": r.source_chunks or ([r.chunk] if r.chunk else []),
        }
        for i, r in enumerate(rows)
    ]


def compare_rows(rows: list[ResultRow], left: int, right: int, mode: str = "comparison", changed: str = "") -> dict:
    """Validate first; compute through qa_routes only for compatible, unambiguous quantities."""

    def reject(reason: str) -> dict:
        return {"compatible": False, "reason": reason}

    if mode not in ("comparison", "ablation"):
        return reject("Choose comparison or ablation.")
    if left == right or min(left, right) < 0 or max(left, right) >= len(rows):
        return reject("Choose two different available rows.")
    a, b = rows[left], rows[right]
    selected = inspect_rows([a, b])
    for i, item in zip((left, right), selected, strict=True):
        item["id"] = i
    reason, condition = pair_compatibility(a, b, mode, changed)
    if reason:
        return reject(reason)
    change = ablation_change(a, b)
    assert change is not None
    delta_unit = "percentage points" if result_unit(a) == "%" else (result_unit(a) or "score units")
    fact = comparison_fact((a.metric, a.dataset, a.setting), [a, b]).as_dict() if mode == "comparison" else None
    return {
        "compatible": True,
        "mode": mode,
        "rows": selected,
        "changed_condition": condition,
        "absolute": change["absolute"],
        "absolute_text": change["absolute_text"],
        "absolute_unit": delta_unit,
        "relative": change["relative"],
        "relative_text": change["relative_text"],
        "effect": change["effect"],
        "direction": change["direction"],
        "ranking": fact,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--graph-json", required=True)
    ap.add_argument("--left", type=int)
    ap.add_argument("--right", type=int)
    ap.add_argument("--mode", choices=("comparison", "ablation"), default="comparison")
    ap.add_argument("--changed", choices=("model", "setting"), default="model")
    args = ap.parse_args()
    from pathlib import Path

    tables, title = load(Path(args.graph_json))
    rows = [r for t in tables for r in t.rows]
    out: dict = {"paper": title, "rows": inspect_rows(rows)}
    if args.left is not None and args.right is not None:
        out["comparison"] = compare_rows(rows, args.left, args.right, args.mode, args.changed)
    print(json.dumps(out, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
