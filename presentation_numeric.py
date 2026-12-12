"""Conservative numeric checks for grounded editable charts; no generated comparisons."""

from __future__ import annotations

import math
import re
from typing import Any

from results_core import group_key, parse_number, value_conflict
from results_settings import parse_quantities

SCALAR = re.compile(
    r"\s*[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+|\s*[·×x*]\s*10\s*\^\s*\{?[−+-]?\d+\}?)?"
    r"\s*(?P<unit>%|[a-zA-Zµμ]+(?:/[a-zA-Zµμ]+)?)?\s*"
)


def compatible_key(result: Any) -> tuple | None:
    """Extend shared groups conservatively with table, printed unit and parsed conditions."""
    row = result.row
    base = group_key(row)
    scalar = SCALAR.fullmatch(str(row.get("value", "")))
    number = parse_number(row.get("value"))
    if not all(base) or not scalar or number is None or not math.isfinite(number):
        return None
    if row.get("higher_is_better") not in ("yes", "no"):
        return None

    def norm(value):
        return " ".join(str(value).split()).casefold()

    return (
        *map(norm, base),
        norm(result.table),
        norm(row.get("group", "")),
        tuple(parse_quantities(str(row.get("setting", "")))),
        scalar.group("unit") or "",
        row["higher_is_better"],
    )


def chart_verdict(results: list[Any]) -> tuple[bool, list[str]]:
    """Require clean, distinct scalar rows under identical recorded conditions."""
    reasons = []
    keys = {compatible_key(r) for r in results}
    if len(results) < 2 or len(keys) != 1 or None in keys:
        reasons.append("incompatible_or_missing_conditions_units_direction")
    labels = [str(r.row.get("model", "")) for r in results]
    if len(set(labels)) != len(labels) or any(not label for label in labels):
        reasons.append("duplicate_or_missing_model_labels")
    if any(r.warnings or r.row.get("conflicts") or value_conflict(r.row) for r in results):
        reasons.append("conflicting_or_unverified_rows")
    if len(results) > 6 or any(len(label) > 55 for label in labels):
        reasons.append("chart_labels_require_table")
    from presentation_render import chart_context_fits  # the renderer's own measure, so a planned chart renders

    if any(sum(len(str(r.row.get(k, ""))) for k in ("metric", "dataset", "setting")) > 105 for r in results) or (
        results and not chart_context_fits(results)
    ):
        reasons.append("experimental_labels_require_table")
    return not reasons, reasons


def source_warnings(row: dict, texts: list[str]) -> list[str]:
    """Flag observable source-context loss; never repair extracted labels or numeric values."""
    warnings = []
    value = parse_number(row.get("value"))

    def normal(text):
        return re.sub(r"[^a-z0-9]", "", str(text).casefold())

    labels = set()
    for text in texts:
        if value is not None and str(row.get("value", "")).strip().endswith("%"):
            for match in re.finditer(r"\b(?:by|improvement of|increase of|decrease of)\s+([\d.,]+\s*%)", text, re.I):
                if parse_number(match.group(1)) == value:
                    warnings.append("relative_value_requires_comparison_context")
        for line in text.splitlines():
            if " — " in line:
                label = line.split(" — ", 1)[0].strip()
                if normal(label) == normal(row.get("model", "")):
                    labels.add(label)
            if line.startswith("Columns:"):
                columns = [normal(c) for c in line.split(":", 1)[1].split("|")]
                if len(columns) != len(set(columns)):
                    warnings.append("source_table_headers_ambiguous")
        if re.search(r"\bTraining\s*:", text) and not row.get("setting"):
            warnings.append("source_training_conditions_unverified")
        if re.search(r"vision\s*tokens?", text, re.I) and not re.search(r"tokens?", str(row.get("setting", "")), re.I):
            warnings.append("source_token_budget_unverified")
    if len(labels) > 1:
        warnings.append("source_model_qualifiers_collapsed")
    return sorted(set(warnings))
