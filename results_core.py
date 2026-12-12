"""
results_core.py — parsing, grouping, ranking and conflict flags for SCORED_ON results.

One implementation of "what is this reported number and who won", shared by every consumer of
the graph's SCORED_ON edges, whatever the source: the offline `<stem>.graph.json`
(results_table.py, export_pptx.py) or Neo4j records (summarize_v2.comparison_tables, and the
chat engine's results lookup). Every function takes plain row dicts or `ResultRow`s. A dict may use
the graph.json names (`src`, `tgt`, `higher_is_better`, `source_chunks`) or the Cypher aliases
(`model`, `metric`, `hib`, `chunks`).

Values stay the strings printed in the paper; numbers are parsed only to compare and rank.
Nothing here drops a row. Disagreements are flagged on the row (`conflicts`) instead.

Design notes: docs/design/results_table.md.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

from doc_utils import numeric_tokens, parse_result_quantity

TEXT_GROUP = "Reported in the text"  # SCORED_ON edges that came from sentences, not tables
CONFLICT_VALUES = "multiple_values"  # one edge holds more than one distinct number
CONFLICT_TABLES = "multiple_tables"  # one (model, metric, dataset, setting) in several source tables
# On ResultRow, kept out of the JSON export (its bytes feed the Results page and the PPTX).
HIDDEN_ROW_FIELDS = ("table", "values", "conflicts", "pages", "source_chunks", "value_tables", "captions", "unit")


@dataclass
class ResultRow:
    model: str
    metric: str
    dataset: str
    setting: str
    value: str
    higher_is_better: str  # "yes" / "no" / "unknown", as kg_v2 typed the column
    group: str = ""  # row group in the source table ("Pipeline models")
    page: int | None = None
    chunk: str = ""
    best: bool = False
    table: str = ""  # source table label; "" for a score taken from a sentence
    values: list[str] = field(default_factory=list)  # every distinct value the edge(s) carried
    conflicts: list[str] = field(default_factory=list)  # "<kind>: <detail>", see flag_conflicts
    pages: list[int] = field(default_factory=list)  # every page of the chunks behind the edge
    source_chunks: list[str] = field(default_factory=list)  # every chunk id behind the edge, to cite
    value_tables: dict[str, str] = field(default_factory=dict)  # value text → the table that printed it ('' = text)
    captions: list[str] = field(default_factory=list)  # captions of the tables behind the edge
    unit: str = ""  # the unit the column header prints ("min." for "Time (min.)"), '' when none

    @property
    def number(self) -> float | None:
        """`value` parsed for comparing (the text itself stays as printed in the paper)."""
        return parse_number(self.value)

    @property
    def direction(self) -> str | None:
        """ "higher" / "lower" when kg_v2 typed the column, else None."""
        return better_direction(self.higher_is_better)


Row = ResultRow | Mapping[str, Any]
R = TypeVar("R", bound=ResultRow | Mapping[str, Any])  # a function returns the row type it was given

# Accepted spellings per field: graph.json relation keys first, then the Cypher aliases.
_ALIASES = {
    "model": ("model", "src"),
    "metric": ("metric", "tgt"),
    "higher_is_better": ("higher_is_better", "hib"),
    "chunks": ("source_chunks", "chunks"),
}


def _get(row: Row, name: str, default: Any = None) -> Any:
    for key in _ALIASES.get(name, (name,)):
        v = row.get(key) if isinstance(row, Mapping) else getattr(row, key, None)
        if v is not None:
            return v
    return default


def _set(row: Row, name: str, value: Any) -> None:
    if isinstance(row, MutableMapping):
        row[name] = value
    else:
        setattr(row, name, value)


def _text(row: Row, name: str) -> str:
    return str(_get(row, name, ""))


def _hib(row: Row) -> str:
    v = _get(row, "higher_is_better", "unknown")
    if isinstance(v, bool):
        return "yes" if v else "no"
    return str(v)


# ─────────────────────────────────────────────
# NUMBERS
# ─────────────────────────────────────────────


def parse_number(value: Any) -> float | None:
    """Mean of one complete result quantity, preserving exponent and unit parsing.
    Legacy resolution strings retain their first dimension. Invalid cells return None.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value)
    quantity = parse_result_quantity(text)
    if quantity is not None:
        try:
            number = float(quantity.mean)
            return number if math.isfinite(number) else None
        except (ValueError, OverflowError):
            return None
    # Preserve the historical first dimension for legacy resolution strings. These
    # are never admitted as table result cells. Other partial/merged values fail closed.
    if re.fullmatch(r"\s*\d+(?:\.\d+)?\s*[x×]\s*\d+(?:\.\d+)?\s*", text):
        return float(numeric_tokens(text)[0])
    return None


def better_direction(higher_is_better: Any) -> str | None:
    """ "higher" / "lower" for a typed column, None when kg_v2 could not tell."""
    hib = "yes" if higher_is_better is True else "no" if higher_is_better is False else str(higher_is_better)
    return {"yes": "higher", "no": "lower"}.get(hib)


# ─────────────────────────────────────────────
# GROUPING, RANKING, BEST
# ─────────────────────────────────────────────
def group_key(row: Row) -> tuple[str, str, str]:
    """The comparison a row belongs to: (metric, dataset, setting), as printed."""
    return (_text(row, "metric"), _text(row, "dataset"), _text(row, "setting"))


def group_rows(rows: Iterable[R]) -> dict[tuple[str, str, str], list[R]]:
    """Rows by comparison, in first-seen order."""
    groups: dict[tuple[str, str, str], list[R]] = {}
    for r in rows:
        groups.setdefault(group_key(r), []).append(r)
    return groups


# ─────────────────────────────────────────────
# ALIGNING ROWS ACROSS ROW IDENTITIES (FYP-38)
# ─────────────────────────────────────────────
# `group_key` compares rows whose setting is identical. kg_v2 also stores what identifies a table
# *row* in the setting (`Tokens=100; Mode=Small` for DeepSeek-OCR's Small mode, `Tokens=2352` for
# Nougat), so modes and baselines never share a setting. The edge's `row_setting` lists those parts.
# What remains of the setting (the column's language / category path, a condition printed in a
# header) is the experiment; rows are comparable when it, the metric and the dataset are equal.
IDENTITY_KEYS = frozenset({"mode"})  # row identity for graphs written before `row_setting` existed


def setting_parts(setting: str) -> list[str]:
    return [p.strip() for p in str(setting or "").split(";") if p.strip()]


def split_row_identity(row: Row) -> tuple[list[str], list[str]]:
    """(condition parts, identity parts) of a row's setting. Identity is what the edge's
    `row_setting` lists, or, without it, any `Mode=...` part. A row without identity parts
    keeps its whole setting as the condition."""
    parts = setting_parts(_text(row, "setting"))
    listed = setting_parts(_text(row, "row_setting"))
    if not listed:
        listed = [p for p in parts if p.split("=", 1)[0].strip().lower() in IDENTITY_KEYS and "=" in p]
    identity: list[str] = []
    condition = list(parts)
    for p in listed:
        if p in condition:  # one occurrence each: a repeated condition part stays a condition
            condition.remove(p)
            identity.append(p)
    return condition, identity


def comparison_key(row: Row) -> tuple[str, str, str]:
    """The experiment a row belongs to: (metric, dataset, setting without its row-identity parts)."""
    condition, identity = split_row_identity(row)
    return (_text(row, "metric"), _text(row, "dataset"), "; ".join(condition) if identity else _text(row, "setting"))


def identity_label(row: Row) -> str:
    """The row's identity as stored ("Tokens=100; Mode=Small"); empty when it has none."""
    return "; ".join(split_row_identity(row)[1])


def align_rows(rows: Iterable[R]) -> dict[tuple[str, str, str], list[R]]:
    """Rows by experiment (`comparison_key`), in first-seen order. Modes and budgets of one model,
    and baselines with their own budgets, land together; English never meets Chinese, nor overall
    formula, nor a condition printed in a header (`Vision Tokens=64` vs `=100`)."""
    groups: dict[tuple[str, str, str], list[R]] = {}
    for r in rows:
        groups.setdefault(comparison_key(r), []).append(r)
    return groups


def comparison_direction(rows: Iterable[Row]) -> str:
    """ "yes" / "no" when every typed row agrees, "unknown" when none is typed, "mixed" when
    typed rows disagree. Only the first two allow a ranking."""
    known = {d for r in rows if (d := _hib(r)) in ("yes", "no")}
    return known.pop() if len(known) == 1 else "mixed" if known else "unknown"


def rank_key(row: Row, higher_is_better: Any = None) -> tuple:
    """Sort key, best first: numbers by metric direction (higher descending, anything else
    ascending), unparsable values last, ties by model name. `higher_is_better` overrides the
    row's own direction (a comparison takes the first known direction of its members)."""
    v = parse_number(_get(row, "value"))
    model = _text(row, "model").lower()
    if v is None:
        return (1, 0.0, model)
    hib = _hib(row) if higher_is_better is None else str(higher_is_better)
    return (0, -v if hib == "yes" else v, model)


def rank_rows(rows: Iterable[R], higher_is_better: Any = None) -> list[R]:
    """Rows best first. Meant for one comparison; stable, so equal ties keep their order."""
    return sorted(rows, key=lambda r: rank_key(r, higher_is_better))


def sort_key(row: Row) -> tuple:
    """Display order of a table: by comparison, then rank within it."""
    metric, dataset, setting = group_key(row)
    return (metric.lower(), dataset.lower(), setting.lower(), rank_key(row))


def best_rows(rows: Iterable[R]) -> list[R]:
    """The winners of every comparison (same metric, dataset and setting). A comparison needs
    at least two parsable values and one known direction shared by all its rows; every row that
    ties for best is a winner."""
    winners: list[R] = []
    for members in group_rows(rows).values():
        scored = [(v, r) for r in members if (v := parse_number(_get(r, "value"))) is not None]
        direction = {_hib(r) for r in members}
        if len(scored) < 2 or len(direction) != 1 or direction & {"unknown", ""}:
            continue
        pick = max if direction == {"yes"} else min
        best = pick(v for v, _ in scored)
        winners.extend(r for v, r in scored if v == best)
    return winners


def mark_best(rows: Sequence[R]) -> list[R]:
    """Set `best` on every row (a winner of best_rows or not) and return the winners."""
    winners = best_rows(rows)
    ids = {id(r) for r in winners}
    for r in rows:
        _set(r, "best", id(r) in ids)
    return winners


# ─────────────────────────────────────────────
# CONFLICTS
# ─────────────────────────────────────────────
def row_values(row: Row) -> list[str]:
    """Every distinct value text a row carries: `value`, then the edge's `values` list."""
    extra = _get(row, "values", ())
    if isinstance(extra, str):
        extra = (extra,)
    out: list[str] = []
    for v in (_get(row, "value", ""), *extra):
        s = str(v).strip()
        if s and s not in out:
            out.append(s)
    return out


def distinct_numbers(values: Iterable[Any]) -> list[tuple[float, str]]:
    """(number, first text that read as it) for each distinct parsed number, in order.
    "28.4" and "28.40%" are one number; "n/a" is none."""
    seen: dict[float, str] = {}
    for v in values:
        n = parse_number(v)
        if n is not None:
            seen.setdefault(float(f"{n:.12g}"), str(v).strip())
    return list(seen.items())


def value_conflict(row: Row) -> str | None:
    """Flag for one edge whose values disagree: more than one distinct parsed number. Each value
    names the table that printed it when the edge knows ("9.93 ± 1.67 [Table 4] | 2.89 ± 1.61 [Table 5]")
    and the tables differ, so two tables with the same headers are not read as one disputed cell."""
    nums = distinct_numbers(row_values(row))
    if len(nums) > 1:
        sources = _get(row, "value_tables", None) or {}
        tagged = len({sources.get(text, "") for _, text in nums}) > 1
        return f"{CONFLICT_VALUES}: " + " | ".join(
            f"{text} [{sources.get(text) or TEXT_GROUP}]" if tagged else text for _, text in nums
        )
    return None


def table_values(row: Row) -> list[tuple[str, str]]:
    """[(table, value)] when each distinct number of an edge comes from a table of its own: two
    tables with the same headers (pacbayes Table 4's bound and Table 5's test value for one row),
    not one disputed cell. [] when there is one number, a table printed two of them, or a number
    came from a sentence: those stay conflicts."""
    nums = distinct_numbers(row_values(row))
    sources = _get(row, "value_tables", None) or {}
    tables = [str(sources.get(text, "")) for _, text in nums]
    if len(nums) < 2 or "" in tables or len(set(tables)) < len(tables):
        return []
    return [(table, text) for table, (_, text) in zip(tables, nums, strict=True)]


def disputed(row: ResultRow) -> list[str]:
    """`row.conflicts` without the multiple_values flag when table_values explains it."""
    split = bool(table_values(row))
    return [c for c in row.conflicts if not (split and c.startswith(f"{CONFLICT_VALUES}:"))]


def _identity(row: Row) -> tuple[str, str, str, str]:
    """(model, metric, dataset, setting), case- and space-insensitive like kg_v2's merge key."""
    return tuple(  # type: ignore[return-value]
        " ".join(_text(row, f).split()).casefold() for f in ("model", "metric", "dataset", "setting")
    )


def table_conflicts(rows: Iterable[Row]) -> dict[int, str]:
    """`id(row)` → flag for rows whose (model, metric, dataset, setting) two or more different
    source tables report. Text-sourced rows (no table) count as the source TEXT_GROUP. The flag
    is raised whether or not the numbers agree; it lists each source's value."""
    by_identity: dict[tuple, list[Row]] = {}
    for r in rows:
        if row_values(r):
            by_identity.setdefault(_identity(r), []).append(r)
    flags: dict[int, str] = {}
    for members in by_identity.values():
        sources: dict[str, list[str]] = {}
        for r in members:
            vals = sources.setdefault(str(_get(r, "table", "") or "") or TEXT_GROUP, [])
            vals.extend(v for v in row_values(r) if v not in vals)
        if len(sources) > 1:
            detail = " | ".join(f"{src} ({' / '.join(vals)})" for src, vals in sources.items())
            for r in members:
                flags[id(r)] = f"{CONFLICT_TABLES}: {detail}"
    return flags


def flag_conflicts(rows: Sequence[R]) -> list[R]:
    """Set `conflicts` (a list of "<kind>: <detail>" strings, empty when clean) on every row and
    return the rows that have any. Detects:
      - `multiple_values`: one edge's `value`/`values` hold more than one distinct number;
      - `multiple_tables`: two different source tables report the same
        (model, metric, dataset, setting).
    Rows are never dropped or changed otherwise; call it on the whole result set, not per table."""
    by_table = table_conflicts(rows)
    flagged: list[R] = []
    for r in rows:
        flags = [f for f in (value_conflict(r), by_table.get(id(r))) if f]
        _set(r, "conflicts", flags)
        if flags:
            flagged.append(r)
    return flagged


# ─────────────────────────────────────────────
# ROWS FROM EDGES
# ─────────────────────────────────────────────
def row_from_edge(edge: Mapping[str, Any]) -> ResultRow:
    """A ResultRow from one SCORED_ON edge: a graph.json relation or a Neo4j record (see the
    aliases at the top). The value is kept as printed, stripped. `source_chunks` / `chunks` must
    be a flat list; `page` / `chunk` are the first of `pages` / `source_chunks`, which are kept whole."""
    pages = _get(edge, "pages") or []
    chunks = _get(edge, "chunks") or []
    row = ResultRow(
        model=_text(edge, "model"),
        metric=_text(edge, "metric"),
        dataset=_text(edge, "dataset"),
        setting=_text(edge, "setting"),
        value=_text(edge, "value").strip(),
        higher_is_better=_hib(edge),
        group=_text(edge, "group"),
        page=pages[0] if pages else None,
        chunk=chunks[0] if chunks else "",
        table=_text(edge, "table"),
        pages=list(pages),
        source_chunks=list(chunks),
        captions=[str(c) for c in (_get(edge, "captions") or []) if str(c).strip()],
        unit=_text(edge, "unit").strip(),
    )
    row.values = row_values({"value": row.value, "values": _get(edge, "values", ())})
    tables = list(_get(edge, "value_tables") or [])
    raw_values = list(_get(edge, "values") or [])
    if tables and len(tables) == len(raw_values):
        row.value_tables = {str(v).strip(): str(t) for v, t in zip(raw_values, tables, strict=True)}
    return row
