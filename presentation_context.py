"""Source-bound measurement labels and conservative table/prose conflict records."""

from __future__ import annotations

import re

from pydantic import Field

from presentation_evidence import EvidenceBundle, Result, Schema
from presentation_numeric import SCALAR
from results_core import parse_number


class NumericConflict(Schema):
    selected_value: str
    other_row_id: str
    other_value: str
    other_table: str
    source_ids: list[str] = Field(default_factory=list)
    pages: list[int] = Field(default_factory=list)


class ResultContext(Schema):
    unit: str | None = None
    header: str | None = None
    source_ids: list[str] = Field(default_factory=list)
    conflicts: list[NumericConflict] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def _normal(text):
    return re.sub(r"[^a-z0-9]", "", str(text).casefold())


def _source_ids(bundle, result):
    chunks = {loc.chunk_id for loc in result.locations}
    return sorted(s.id for s in bundle.sources if s.resolved and any(loc.chunk_id in chunks for loc in s.locations))


def _header_unit(metric, header):
    base = re.sub(r"\([^)]*\)|[↑↓]", "", header).strip()
    metric_base = re.sub(r"\([^)]*\)|[↑↓]", "", metric).strip()
    header_key, metric_key = _normal(base), _normal(metric_base)
    if header_key == "token" and metric_key == "tokens":
        metric_key = "token"
    if header_key != metric_key:
        return None
    match = re.search(r"\(([^)]+)\)", header)
    return match[1].strip() if match else None


def measurement_context(bundle: EvidenceBundle, result: Result) -> ResultContext:
    """Read a unit only from a bound header or the exact printed scalar value."""
    source_ids = _source_ids(bundle, result)
    matches = []
    for source in bundle.sources:
        if source.id not in source_ids:
            continue
        for line in source.text.splitlines():
            if not line.startswith("Columns:"):
                continue
            for header in line.partition(":")[2].split("|"):
                unit = _header_unit(str(result.row.get("metric", "")), header.strip())
                if unit:
                    matches.append((unit, header.strip(), source.id))
    units = {unit for unit, _, _ in matches}
    if len(units) == 1:
        unit = next(iter(units))
        return ResultContext(
            unit=unit,
            header=sorted(header for _, header, _ in matches)[0],
            source_ids=sorted({sid for _, _, sid in matches}),
        )
    if len(units) > 1:
        return ResultContext(source_ids=source_ids, warnings=["ambiguous_source_units"])
    scalar = SCALAR.fullmatch(str(result.row.get("value", "")))
    if scalar and scalar.group("unit"):
        return ResultContext(unit=scalar.group("unit"), source_ids=source_ids)
    inline = re.fullmatch(
        r"\s*[+-]?\d+(?:\.\d+)?\s*(%|×|[a-zA-Zµμ]+(?:/[a-zA-Zµμ]+)?)\s*", str(result.row.get("value", ""))
    )
    if inline:
        return ResultContext(unit=inline[1], source_ids=source_ids)
    return ResultContext(source_ids=source_ids, warnings=["unit_not_recorded"])


def _experiment(result):
    row = result.row
    # Descriptive dataset suffixes may carry the task identity in prose. Preserve
    # every actual qualifier, including shot count, split and model variant.
    tokens = re.findall(r"[a-z]+|\d+", (str(row.get("dataset", "")) + " " + str(row.get("setting", ""))).casefold())
    tokens = [token for token in tokens if token not in {"translation", "task", "benchmark", "dataset", "corpus"}]
    return _normal(row.get("model", "")), _normal(row.get("metric", "")), tuple(tokens)


def result_contexts(bundle: EvidenceBundle, selected_ids: set[str]) -> dict[str, ResultContext]:
    """Retain explicit disagreements without adjudicating scientific truth.

    Only exact model/variant, metric and experiment labels may join a table row
    to a prose row. Approximate cells and genuinely different settings stay apart.
    """
    contexts = {}
    for result in bundle.results:
        if result.id not in selected_ids:
            continue
        context = measurement_context(bundle, result)
        identity = _experiment(result)
        scalar = SCALAR.fullmatch(str(result.row.get("value", "")))
        if scalar and all(identity) and not re.search(r"reported.*text", result.table, re.I):
            for other in bundle.results:
                if (
                    not re.search(r"reported.*text", other.table, re.I)
                    or _experiment(other) != identity
                    or not SCALAR.fullmatch(str(other.row.get("value", "")))
                    or parse_number(result.row.get("value")) == parse_number(other.row.get("value"))
                ):
                    continue
                other_context = measurement_context(bundle, other)
                if context.unit != other_context.unit:
                    # Missing units cannot establish percentage/fraction or
                    # currency equivalence, even when metric names match.
                    continue
                context.conflicts.append(
                    NumericConflict(
                        selected_value=str(result.row["value"]),
                        other_row_id=other.id,
                        other_value=str(other.row["value"]),
                        other_table=other.table,
                        source_ids=_source_ids(bundle, other),
                        pages=sorted({p for loc in other.locations for p in loc.pages}),
                    )
                )
        context.conflicts.sort(key=lambda c: (c.other_table, c.other_value, c.other_row_id))
        contexts[result.id] = context
    return contexts


def metric_label(result: Result, context: ResultContext | None) -> str:
    """Keep original metric words and append a verified unit only once."""
    label = str(result.row.get("metric", ""))
    if context and context.unit and not re.search(r"\(" + re.escape(context.unit) + r"\)", label):
        label += f" ({context.unit})"
    return label
