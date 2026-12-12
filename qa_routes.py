"""
qa_routes.py — route chat questions by type and answer the numeric ones from code. No LLM.

The chat plan call (qa_engine_v2.plan_query) labels each question `factual`, `lookup`,
`comparison`, `ablation` or `other` and names its slots (models, metrics, datasets, settings,
and for an ablation the full and the ablated configuration). For the three numeric types this
module reads the matching SCORED_ON rows with `results_lookup` and turns them into citable
`[R#]` evidence:

  lookup      one line per row (`format_result_row`);
  comparison  per (metric, dataset, setting), a ranking computed here with the metric direction
              ("A 88.5 > B 87.1"), plus the rows; for a setting condition ("under 100 tokens")
              also a ranking across the settings that meet it;
  ablation    the full and the ablated row of one (metric, dataset), and the difference computed
              here (absolute, and relative where it makes sense), plus the rows.

Every `ResultFact` keeps the `source_chunks` of its rows, so an `[R#]` citation is verified
against, and rendered as, the passages the numbers came from. Conflicting rows are shown as
conflicting, never resolved. No rows (or routing off, or a non-numeric question) means the chat
answers exactly as before. `QA_ROUTING=0` turns routing off. Notes: docs/agents/generation.md.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal, localcontext
from itertools import pairwise
from typing import Any

from doc_utils import parse_result_quantity
from results_compat import pair_compatibility, result_unit
from results_core import (
    IDENTITY_KEYS,
    ResultRow,
    disputed,
    distinct_numbers,
    group_rows,
    mark_best,
    parse_number,
    rank_rows,
    setting_parts,
    table_values,
)
from results_lookup import format_result_row, normalise_term, results_lookup
from results_settings import parse_quantities, quantity_term, split_by_condition

_log = logging.getLogger("qa_routes")

QUESTION_TYPES = ("factual", "lookup", "comparison", "ablation", "other")
ROUTED_TYPES = ("lookup", "comparison", "ablation")
DEFAULT_ROUTE = "default"  # today's path: vector + graph context only

MIN_TERM_CHARS = 3  # normalised; "QA" or "R" would match far too much as a substring
EXACT_SLOTS = ("models", "metrics")  # results_lookup matches a short name there exactly ("T5", "F1")
MAX_RESULT_ROWS = 12  # [R#] rows in the context
MAX_COMPUTED_FACTS = 6  # computed rankings / differences in the context
LOOKUP_LIMIT = 200  # edges read per lookup (results_lookup logs when it is hit)
CONFLICT_NOTE = "conflicting observations, report every value"
TABLES_NOTE = "each table reports its own value, give each value with its table"


def routing_enabled() -> bool:
    """`QA_ROUTING` (default on). 0 / false / no / off: every question takes today's path,
    so the A/B chat evaluation can run variant A. Read per question, not at import."""
    return os.getenv("QA_ROUTING", "1").strip().lower() not in ("0", "false", "no", "off")


def _short_ok(slot: str, text: str) -> bool:
    """A short term that is still safe: a model or metric name (matched exactly by
    results_lookup) or a setting that is only a quantity ("64", "<64"; matched by number)."""
    return slot in EXACT_SLOTS or (slot == "settings" and quantity_term(text) is not None)


# "Table 4" in a slot names where the rows are printed, not a setting: as a setting term it matched no
# row, emptied the lookup and turned the whole-group read off (STAIR Table 4, dual Table 6).
_TABLE_TERM = re.compile(r"^\s*(?:table|tab\.)\s*([a-z]?\d+[a-z]?)\s*$", re.IGNORECASE)
_TABLE_MENTION = re.compile(r"\btables?\s+([a-z]?\d+[a-z]?)((?:\s*(?:,|and|&|/)\s*[a-z]?\d+[a-z]?\b)*)", re.IGNORECASE)


def table_label(term: str) -> str:
    """ "Table 4" for a term that only names a table ("table 4", "Tab. 4"), else ''."""
    m = _TABLE_TERM.match(str(term or ""))
    return f"Table {m.group(1).upper()}" if m else ""


def tables_in(text: str) -> list[str]:
    """The tables a question names: "Table 2 and Table 3", "Tables 2 and 3" → Table 2, Table 3."""
    out: list[str] = []
    for m in _TABLE_MENTION.finditer(text or ""):
        for num in [m.group(1), *re.findall(r"[a-z]?\d+[a-z]?", m.group(2) or "", re.IGNORECASE)]:
            label = f"Table {num.upper()}"
            if label not in out:
                out.append(label)
    return out


def slot_terms(terms: Iterable[Any] | str | None, slot: str = "") -> list[str]:
    """Slot terms usable as lookup filters: stripped, de-duplicated, and at least
    MIN_TERM_CHARS long once normalised. Shorter ones are dropped and logged, unless
    `_short_ok(slot, term)`: "T5" in `models`, "F1" in `metrics`, "64" in `settings`.
    Trailing sentence punctuation goes too: the plan copies "Ours - det." from the paper's prose,
    the table row is "Ours - det", and a shorter term only widens the CONTAINS match."""
    items = [terms] if isinstance(terms, str) else list(terms or [])
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = str(item or "").strip().strip('"').rstrip(".,;:").strip()
        norm = normalise_term(text)
        if len(norm) < MIN_TERM_CHARS and not (norm and _short_ok(slot, text)):
            if norm:
                _log.info(f"   slot term {text!r} is too short to match safely; ignored")
            continue
        if norm not in seen:
            seen.add(norm)
            out.append(text)
    return out


# ─────────────────────────────────────────────
# EVIDENCE
# ─────────────────────────────────────────────
@dataclass
class ResultFact:
    """One `[R#]` line: a looked-up row or a fact computed from rows."""

    kind: str  # "row" | "comparison" | "ablation"
    text: str
    rows: list[ResultRow]
    data: dict = field(default_factory=dict)  # computed values (ranking, difference)
    label: str = ""  # "R1"…, set when the context is assembled

    @property
    def chunks(self) -> list[str]:
        """Every source chunk of the rows behind the line, in order, without repeats."""
        return list(dict.fromkeys(c for r in self.rows for c in r.source_chunks if c))

    def as_dict(self) -> dict:
        out: dict[str, Any] = {"label": self.label, "kind": self.kind, "text": self.text, "source_chunks": self.chunks}
        if self.kind == "row":
            out.update(row_dict(self.rows[0]))
        else:
            out.update(self.data)
            out["rows"] = [{**row_dict(r), "source_chunks": r.source_chunks} for r in self.rows]
            out["conflicts"] = [c for r in self.rows for c in r.conflicts]
            if len(self.rows) >= 2:
                changed = "model" if self.rows[0].model != self.rows[1].model else "setting"
                reasons = [
                    pair_compatibility(
                        self.rows[0],
                        replace(r, setting=self.rows[0].setting) if self.data.get("across") else r,
                        self.kind,
                        changed,
                    )[0]
                    for r in self.rows[1:]
                ]
                out["display_warning"] = next((reason for reason in reasons if reason), "")
        return out


@dataclass
class RouteResult:
    question_type: str  # what the plan said ("factual" without a plan)
    route: str  # the route taken: lookup / comparison / ablation, or DEFAULT_ROUTE
    facts: list[ResultFact] = field(default_factory=list)
    rows_found: int = 0  # rows the lookup returned, before the context cap
    note: str = ""  # shown under the [R#] lines (e.g. no ablation pair found)
    enabled: bool = True
    anchors: list[ResultRow] = field(default_factory=list)  # rows holding a value the question quotes

    @property
    def routed(self) -> bool:
        return bool(self.facts)

    def summary(self) -> dict:
        """`route` in answer_question's full reply."""
        return {
            "question_type": self.question_type,
            "route": self.route if self.routed else DEFAULT_ROUTE,
            "enabled": self.enabled,
            "rows_found": self.rows_found,
            "rows": sum(f.kind == "row" for f in self.facts),
            "computed": sum(f.kind != "row" for f in self.facts),
        }


def row_dict(row: ResultRow) -> dict:
    return {
        "model": row.model,
        "metric": row.metric,
        "dataset": row.dataset,
        "setting": row.setting,
        "value": row.value,
        "number": row.number,
        "direction": row.direction,
        "table": row.table,
        "pages": list(row.pages),
        "conflicts": list(row.conflicts),
        "best": row.best,
    }


def row_text(row: ResultRow) -> str:
    """format_result_row, with conflicting rows marked so the answer reports every value, and a
    row two tables report (table_values) marked so it names each table's value, not a dispute."""
    line = format_result_row(row)
    if disputed(row):
        return f"{line} — {CONFLICT_NOTE}"
    return f"{line} — {TABLES_NOTE}" if table_values(row) else line


def _what(metric: str, dataset: str, setting: str) -> str:
    out = metric + (f" on {dataset}" if dataset else "")
    return out + (f" ({setting})" if setting else "")


def _conflict_tail(rows: Sequence[ResultRow]) -> str:
    notes = [f"{r.model}: {c}" for r in rows for c in disputed(r)]
    split = [f"{r.model}: " + " | ".join(f"{v} [{t}]" for t, v in table_values(r)) for r in rows if table_values(r)]
    tail = (" Conflicting observations (" + "; ".join(notes) + "); report every value.") if notes else ""
    return tail + ((" Values by table (" + "; ".join(split) + "); give each value with its table.") if split else "")


def lookup_facts(rows: Sequence[ResultRow]) -> list[ResultFact]:
    return [ResultFact("row", row_text(r), [r]) for r in rows]


# ─────────────────────────────────────────────
# COMPARISON
# ─────────────────────────────────────────────
def _direction(rows: Sequence[ResultRow]) -> str | None:
    """The comparison's direction when every row agrees on a known one."""
    dirs = {r.direction for r in rows}
    return dirs.pop() if len(dirs) == 1 and None not in dirs else None


def comparison_fact(key: tuple[str, str, str], members: list[ResultRow], across: str = "") -> ResultFact:
    """A ranking of one (metric, dataset, setting) computed here; `best` is set on the rows.
    With `across` (a setting condition, "'under 100 tokens'"), the members come from different
    settings that meet it: each is named "model [setting]", and the rows' own `best` (which
    means best within their setting) is left alone."""
    if not across:
        mark_best(members)

    def name(r: ResultRow) -> str:
        return f"{r.model} [{r.setting}]" if across else r.model

    direction = _direction(members)
    scored = [r for r in members if r.number is not None]
    unscored = [r for r in members if r.number is None]
    scale = common_scale(scored)
    what = _what(*key) + (f", across settings matching {across}" if across else "")
    if scale:
        what += f", {SCALE_NOTE}"
    data: dict = {"metric": key[0], "dataset": key[1], "setting": key[2], "direction": direction}
    if across:
        data["across"] = across
    if scale:
        data["scale"] = "0-1"
    ranked = direction is not None and len(scored) >= 2

    def number(r: ResultRow) -> float:
        return scale[id(r)] if scale else float(r.number or 0)

    if ranked:
        sign_of = -1 if direction == "higher" else 1
        order = sorted(scored, key=lambda r: (sign_of * number(r), r.model.lower()))
        chain = f"{name(order[0])} {order[0].value}"
        for prev, cur in pairwise(order):
            sign = "=" if number(prev) == number(cur) else (">" if direction == "higher" else "<")
            chain += f" {sign} {name(cur)} {cur.value}"
        top = [r for r in order if number(r) == number(order[0])]
        best = [name(r) for r in top]
        if scale and not across:  # mark_best compared the printed numbers, not one scale
            for r in members:
                r.best = any(r is t for t in top)
        text = f"Ranking (computed) on {what}, {direction} is better: {chain}. Best: {', '.join(best)}."
        gap = _two_way_gap(order) if len(order) == 2 and not scale else None
        if gap is not None:  # "how much higher is A than B": the subtraction is done here, not by the model
            data["difference"], data["relative"] = gap["absolute"], gap["relative"]
            first, second = name(order[0]), name(order[1])
            relative = f" ({gap['relative_text']} relative to {second})" if gap["relative_text"] else ""
            text += f" Difference (computed): {first} minus {second} = {gap['absolute_text']}{relative}"
            back = ablation_change(order[0], order[1])  # the other way round: "how much larger is B than A"
            if back is not None:
                data["reverse_relative"] = back["relative"]
                rel = f" ({back['relative_text']} relative to {first})" if back["relative_text"] else ""
                text += f"; {second} minus {first} = {back['absolute_text']}{rel}"
            text += "."
    else:  # listed by name, so the order does not read as a ranking
        order, top, best = sorted(scored, key=lambda r: name(r).lower()), [], []
        why = "the metric direction is unknown or mixed" if len(scored) >= 2 else "fewer than two numeric values"
        text = f"Values on {what} (not ranked: {why}): " + ", ".join(f"{name(r)} {r.value}" for r in order) + "."
    data["ranked"] = ranked
    data["values"] = [
        {"model": r.model, "setting": r.setting, "value": r.value, "number": r.number, "best": any(r is t for t in top)}
        for r in order
    ]
    data["best"] = best
    if unscored:
        text += " Not numeric: " + ", ".join(f"{name(r)} {r.value!r}" for r in unscored) + "."
    return ResultFact("comparison", text + _conflict_tail(members), list(members), data)


def _two_way_gap(order: Sequence[ResultRow]) -> dict | None:
    """The first minus the second of a two-row ranking (`ablation_change` with the second as the
    base), or None when the two values do not share a unit."""
    a, b = (parse_result_quantity(r.value) for r in order)
    if a is None or b is None or a.unit != b.unit:
        return None
    return ablation_change(order[1], order[0])


SCALE_NOTE = "on one 0-1 scale (values above 1 read as percentages)"


def common_scale(rows: Sequence[ResultRow]) -> dict[int, float] | None:
    """`id(row)` → its number on one 0-1 scale when a comparison mixes fractions and percentages of
    one measure: Salt review Table 8 prints IoU as 0.89646 for one study and 91.59 for another, and
    a plain ranking put every percentage first. Mixed means: every value in [0, 100], some a proper
    fraction (0 < v < 1), some above 1, and no unit other than '%'. None otherwise."""
    nums = [(r, r.number) for r in rows if r.number is not None]
    values = [n for _, n in nums if n is not None]
    if len(values) < 2 or any(n < 0 or n > 100 for n in values):
        return None
    if not any(0 < n < 1 for n in values) or not any(n > 1 for n in values):
        return None
    if any(r.unit and r.unit != "%" for r, _ in nums):
        return None
    return {id(r): (n / 100 if n > 1 else n) for r, n in nums if n is not None}


def comparison_facts(rows: Sequence[ResultRow]) -> list[ResultFact]:
    """One computed ranking per (metric, dataset, setting) with at least two rows."""
    return [comparison_fact(k, list(m)) for k, m in group_rows(rows).items() if len(m) >= 2]


# ─────────────────────────────────────────────
# RANK CHANGES: the same rows ranked by two tables
# ─────────────────────────────────────────────
MIN_SHARED_RANKED = 3  # rows two rankings must share before their rank changes are stated
MAX_RANK_CHANGES = 2  # rank-change lines in the context


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _ranking_name(rows: Sequence[ResultRow]) -> str:
    tables = {r.table for r in rows if r.table}
    what = _what(rows[0].metric, rows[0].dataset, rows[0].setting)
    return f"{tables.pop()} ({what})" if len(tables) == 1 else what


def rank_change_fact(first: Sequence[ResultRow], second: Sequence[ResultRow]) -> ResultFact | None:
    """Where the rows two rankings share change places: the same encoders ranked by IoU in ensemble
    Table 2 (U-Net decoder) and Table 3 (LinkNet decoder). Positions count only the shared rows (a tie
    shares the better place); a pair "swaps" when the two rankings order it the other way round. Read
    from two seven-row rankings, Flash-Lite invented swaps and moves. None unless both rankings have one
    known direction, one metric, numbers on one scale, and `MIN_SHARED_RANKED` rows in common."""

    def keyed(rows: Sequence[ResultRow]) -> dict[str, ResultRow]:
        out: dict[str, ResultRow] = {}
        for r in rows:
            if r.number is not None:
                out.setdefault(normalise_term(r.model), r)
        return out

    a, b = keyed(first), keyed(second)
    shared = [k for k in a if k in b]
    direction = _direction([*first, *second])
    if len(shared) < MIN_SHARED_RANKED or direction is None or not first or not second:
        return None
    if normalise_term(first[0].metric) != normalise_term(second[0].metric):
        return None
    if common_scale([a[k] for k in shared]) or common_scale([b[k] for k in shared]):
        return None
    sign = -1 if direction == "higher" else 1

    def places(side: dict[str, ResultRow]) -> dict[str, int]:
        nums = {k: sign * float(side[k].number or 0) for k in shared}
        return {k: 1 + sum(nums[o] < nums[k] for o in shared) for k in shared}

    pa, pb = places(a), places(b)
    name_a, name_b = _ranking_name(first), _ranking_name(second)
    order = sorted(shared, key=lambda k: (pa[k], pb[k], a[k].model.lower()))
    moved = [k for k in order if pa[k] != pb[k]]
    swaps = [(x, y) for i, x in enumerate(order) for y in order[i + 1:]
             if (pa[x] - pa[y]) * (pb[x] - pb[y]) < 0]  # fmt: skip
    text = f"Rank changes (computed) between {name_a} and {name_b}, {len(shared)} rows in both, {direction} is better: "
    if moved:
        text += ", ".join(f"{a[k].model} {_ordinal(pa[k])} → {_ordinal(pb[k])}" for k in moved) + "."
        kept = [k for k in order if k not in moved]
        text += (" Every other row keeps its place: " + ", ".join(f"{a[k].model} {_ordinal(pa[k])}" for k in kept) + "."
                 if kept else " No row keeps its place.")  # fmt: skip
        text += " Pairs whose order swaps: " + "; ".join(f"{a[x].model} / {a[y].model}" for x, y in swaps) + "."
    else:
        text += "every row keeps its place; no pair swaps."
    data = {
        "first": name_a, "second": name_b, "split": len(first), "direction": direction,
        "places": [[a[k].model, pa[k], pb[k]] for k in order],
        "swaps": [[a[x].model, a[y].model] for x, y in swaps],
    }  # fmt: skip
    return ResultFact("rank_change", text, [*first, *second], data)


def rank_change_facts(groups: Sequence[Sequence[ResultRow]]) -> list[ResultFact]:
    """`rank_change_fact` for pairs of comparisons from different tables, at most `MAX_RANK_CHANGES`."""
    out: list[ResultFact] = []
    for i, x in enumerate(groups):
        for y in groups[i + 1 :]:
            tx, ty = {r.table for r in x}, {r.table for r in y}
            if len(tx) == 1 and len(ty) == 1 and tx != ty and (fact := rank_change_fact(x, y)):
                out.append(fact)
    return out[:MAX_RANK_CHANGES]


# ─────────────────────────────────────────────
# LEADS: a named row against the best row nobody named
# ─────────────────────────────────────────────
def _names_row(term: str, row: ResultRow, group: Sequence[ResultRow]) -> bool:
    """The term names the row's model: equal after normalising, or a substring when no row of the
    group is named by equality."""
    t = normalise_term(term)
    if not t:
        return False
    if t == normalise_term(row.model):
        return True
    return t in normalise_term(row.model) and not any(t == normalise_term(r.model) for r in group)


def _excluded(row: ResultRow, exclude: Sequence[str]) -> bool:
    return any(normalise_term(e) and normalise_term(e) in normalise_term(row.model) for e in exclude)


def lead_fact(
    term: str, named: Sequence[str], exclude: Sequence[str], groups: Sequence[Sequence[ResultRow]]
) -> ResultFact | None:
    """How far the row `term` names leads (or trails) the best row of its comparison that no term
    names and `exclude` does not rule out, per comparison of one metric, with the largest and the
    smallest lead when there are several. "In which domain is STAIR's lead over the runner-up
    largest?" (STAIR Table 4) and "by how much does Transformer (big) beat the best single earlier
    model?" (Attention Table 2, `exclude` "Ensemble") were answered from rankings the model read
    wrong. None when no comparison has both rows with a known direction and one unit."""
    entries = []
    rows: list[ResultRow] = []
    for members in groups:
        direction = _direction(members)
        mine = next((r for r in members if _names_row(term, r, members) and r.number is not None), None)
        if direction is None or mine is None:
            continue
        others = [
            r for r in members
            if r is not mine and r.number is not None and not _excluded(r, exclude)
            and not any(_names_row(t, r, members) for t in named)
        ]  # fmt: skip
        if not others or common_scale([mine, *others]):
            continue
        other = rank_rows(others, "yes" if direction == "higher" else "no")[0]
        a, b = parse_result_quantity(mine.value), parse_result_quantity(other.value)
        change = ablation_change(other, mine) if a is not None and b is not None and a.unit == b.unit else None
        if change is None:
            continue
        lead = change["absolute"] if direction == "higher" else -change["absolute"]
        where = (mine.dataset or mine.metric) + (f" ({mine.setting})" if mine.setting else "")
        # every row ahead of the named one, best first ("which harnesses are faster than Freehand?")
        sign = 1 if direction == "higher" else -1
        ahead = [
            r
            for r in rank_rows(others, "yes" if direction == "higher" else "no")
            if sign * float(r.number or 0) > sign * float(mine.number or 0)
        ]
        entries.append((where, mine, other, change, lead, ahead))
        rows.extend(r for r in members if all(r is not seen for seen in rows))
    if not entries:
        return None
    first = entries[0][1]
    metrics = {e[1].metric for e in entries}
    direction = _direction([e[1] for e in entries])
    if len(metrics) != 1 or direction is None:
        return None
    rule = f", rows naming {', '.join(map(repr, exclude))} left out" if exclude else ""

    def ahead_text(m: ResultRow, ahead: Sequence[ResultRow]) -> str:
        if not ahead:
            return ""
        return f"; rows ahead of {m.model}: " + ", ".join(f"{r.model} {r.value}" for r in ahead)

    text = (
        f"Lead (computed) of {first.model} over the best row not named in the question{rule}, "
        f"{first.metric}, {direction} is better: "
        + "; ".join(
            f"{w}: {m.value} vs {o.model} {o.value}, {first.model} minus {o.model} = {c['absolute_text']}"
            + ahead_text(m, a)
            for w, m, o, c, _, a in entries
        )
        + "."
    )
    data: dict = {
        "model": term, "named": list(named), "exclude": list(exclude), "metric": first.metric,
        "direction": direction,
        "leads": [{"where": w, "value": m.value, "other": o.model, "other_value": o.value,
                   "difference": c["absolute"], "ahead": [[r.model, r.value] for r in a]}
                  for w, m, o, c, _, a in entries],
        "differences": [c["absolute"] for *_, c, _, _ in entries],
    }  # fmt: skip
    if len(entries) >= 2:
        big = max(entries, key=lambda e: e[4])
        small = min(entries, key=lambda e: e[4])
        data["largest"], data["smallest"] = big[0], small[0]
        text += (
            f" Largest lead: {big[0]} ({big[3]['absolute_text']}); smallest: {small[0]} ({small[3]['absolute_text']})."
        )
        behind = [e[0] for e in entries if e[5]]
        if behind:  # where the named row is not the best, said once, so no setting is left out
            data["behind_in"] = behind
            best_in = [e[0] for e in entries if not e[5]]
            text += f" {first.model} is not the best row in: {'; '.join(behind)}" + (
                f"; it is the best in: {'; '.join(best_in)}." if best_in else "."
            )
    return ResultFact("lead", text, rows, data)


def lead_facts(groups: Sequence[Sequence[ResultRow]], named: Sequence[str], exclude: Sequence[str]) -> list[ResultFact]:
    """One `lead_fact` per named model and metric over the comparisons given."""
    out = []
    for term in named:
        by_metric: dict[str, list[Sequence[ResultRow]]] = {}
        for members in groups:
            if any(_names_row(term, r, members) for r in members):
                by_metric.setdefault(members[0].metric, []).append(members)
        out += [f for g in by_metric.values() if (f := lead_fact(term, named, exclude, g))]
    return out


# ─────────────────────────────────────────────
# ONE ROW, TWO TABLES
# ─────────────────────────────────────────────
def table_gap_fact(row: ResultRow) -> ResultFact | None:
    """The difference between the two values one row takes in two tables with the same headers:
    pacbayes Table 4's bound 9.93 and Table 5's test value 2.89 for one classifier ("how big is the
    gap?"). None unless exactly two tables give one number each, in one unit."""
    split = table_values(row)
    if len(split) != 2:
        return None
    (ta, va), (tb, vb) = split
    qa, qb = parse_result_quantity(va), parse_result_quantity(vb)
    if qa is None or qb is None or qa.unit != qb.unit:
        return None
    first, second = replace(row, value=va), replace(row, value=vb)
    change = ablation_change(second, first)
    if change is None:
        return None
    text = (
        f"Difference between tables (computed) for {row.model} — {_what(row.metric, row.dataset, row.setting)}: "
        f"{va} [{ta}] minus {vb} [{tb}] = {change['absolute_text']}."
    )
    data = {"tables": [ta, tb], "values": [va, vb], "absolute": change["absolute"], "relative": change["relative"]}
    return ResultFact("tables", text, [row], data)


# ─────────────────────────────────────────────
# ONE CONFIGURATION, SEVERAL TABLES
# ─────────────────────────────────────────────
# A combination is printed differently by different tables: ensemble Table 4's row "U-Net + EfficientNetB7"
# is Table 2's row "EfficientNetB7" under the caption's "U-Net decoder". Neither the merge key nor a
# name lookup brings them together, so a disagreement between the tables went unnoticed.
_COMBINED = re.compile(r"\s*(?:\+|&|\bwith\b)\s*", re.IGNORECASE)
_FILLER = ("decoder", "encoder", "backbone", "model", "with", "and", "ours", "using")


def config_parts(name: str) -> list[str]:
    """The components of a combined name ("U-Net + EfficientNetB7" → unet, efficientnetb7); [] for one."""
    parts = [normalise_term(p) for p in _COMBINED.split(re.sub(r"\((?:ours|proposed)\)", "", name, flags=re.I))]
    parts = [p for p in parts if p]
    return parts if len(parts) >= 2 else []


def _leftover(text: str, parts: Sequence[str]) -> str:
    out = normalise_term(text)
    for word in (*sorted(parts, key=len, reverse=True), *_FILLER):
        out = out.replace(word, "")
    return re.sub(r"[^a-z0-9]", "", out)


def configures(row: ResultRow, parts: Sequence[str]) -> bool:
    """The row is the combination `parts`: its model names one component, the model, the setting or the
    table's caption names each of the others, and neither model nor setting adds anything else
    (an optimizer, a split, a third component)."""
    model, setting = normalise_term(row.model), normalise_term(row.setting)
    captions = normalise_term(" ".join(row.captions))
    if not any(p in model for p in parts) or not all(p in model or p in setting or p in captions for p in parts):
        return False
    return not _leftover(row.model, parts) and not _leftover(row.setting, parts)


def _dataset_key(dataset: str) -> str:
    return normalise_term(dataset).replace("dataset", "")


def _by_table(rows: Sequence[ResultRow]) -> dict[str, str]:
    """table → the value it prints, over rows of one configuration (a row two tables report counts twice)."""
    out: dict[str, str] = {}
    for r in rows:
        for table, value in table_values(r) or [(r.table, r.value)]:
            if table:
                out.setdefault(table, value)
    return out


def _configured(term: str, datasets: Sequence[str], pool: Sequence[ResultRow], metric: str) -> list[ResultRow]:
    parts = config_parts(term)
    wanted = [_dataset_key(d) for d in datasets if _dataset_key(d)]
    rows = [r for r in pool if r.metric == metric and parts and configures(r, parts)]
    keys = {_dataset_key(r.dataset) for r in rows if _dataset_key(r.dataset)}
    if wanted:  # a row without a dataset may be the one asked about; another dataset is not
        return [r for r in rows if not _dataset_key(r.dataset) or any(w in _dataset_key(r.dataset) for w in wanted)]
    # unasked, a row without a dataset joins only when every other row names the same one
    return rows if len(keys) <= 1 else [r for r in rows if _dataset_key(r.dataset)]


def agreement_fact(term: str, datasets: Sequence[str], pool: Sequence[ResultRow]) -> ResultFact | None:
    """Whether the tables agree on the combination `term` (per metric, the first that two tables print
    with different numbers), and, when one table differs from the rest, whether a sibling row of that
    table holds the others' value while the others give the sibling this table's value: the two look
    swapped. Built from `pool` alone, so `validate_computed_fact` can recompute it. None when the
    tables agree, or fewer than two print the combination."""
    for metric in dict.fromkeys(r.metric for r in pool):
        mine = _configured(term, datasets, pool, metric)
        printed = _by_table(mine)
        if len(printed) < 2 or len(distinct_numbers(printed.values())) < 2:
            continue
        listing = "; ".join(f"{t} {v}" for t, v in printed.items())
        text = f"Cross-table check (computed) for {term} — {metric}: {listing}. The tables disagree."
        data: dict = {"model": term, "datasets": list(datasets), "metric": metric, "values": dict(printed)}
        by_number: dict[float, list[str]] = {}
        for t, v in printed.items():
            if (n := parse_number(v)) is not None:
                by_number.setdefault(n, []).append(t)
        odd = [ts[0] for ts in by_number.values() if len(ts) == 1]
        if len(by_number) == 2 and len(odd) == 1:
            table, others = odd[0], [t for t in printed if t != odd[0]]
            here, there = parse_number(printed[table]), parse_number(printed[others[0]])
            for sib in pool:
                mismatch = sib.metric != metric or sib.table != table or parse_number(sib.value) != there
                if mismatch or any(sib is m for m in mine) or not config_parts(sib.model):
                    continue
                elsewhere = {
                    t: v for t, v in _by_table(_configured(sib.model, datasets, pool, metric)).items() if t != table
                }
                if elsewhere and all(parse_number(v) == here for v in elsewhere.values()):
                    data["swapped_with"] = sib.model
                    text += (
                        f" {table} gives {term} {printed[table]} and {sib.model} {sib.value}; "
                        f"{', '.join(others)} give {term} {printed[others[0]]} and {', '.join(elsewhere)} give "
                        f"{sib.model} {next(iter(elsewhere.values()))}: the two values look swapped in {table}."
                    )
                    break
        return ResultFact("agreement", text, list(pool), data)
    return None


def agreement_facts(driver, models: Sequence[str], metrics: Sequence[str], datasets: Sequence[str]) -> list[ResultFact]:
    """`agreement_fact` for each combined model name the question uses (at most two): one read for the
    combination's rows by component, one for the odd table's rows, one for a sibling's rows."""
    out = []
    for term in [m for m in models if config_parts(m)][:2]:
        pool = _lookup(driver, False, model=config_parts(term), metric=list(metrics))
        fact = agreement_fact(term, datasets, pool)
        if fact and "values" in fact.data:
            printed = fact.data["values"]
            nums = [parse_number(v) for v in printed.values()]
            odd = [t for t, n in zip(printed, nums, strict=True) if nums.count(n) == 1]
            if len(odd) == 1:  # the odd table's other rows, and their components' rows elsewhere
                table_rows = _lookup(driver, False, table=odd, metric=[fact.data["metric"]])
                siblings = [p for r in table_rows for p in config_parts(r.model) if r.model != term]
                pool = _union(pool, table_rows, _lookup(driver, False, model=siblings, metric=[fact.data["metric"]]))
                fact = agreement_fact(term, datasets, pool) or fact
        if fact:
            out.append(fact)
    return out


# ─────────────────────────────────────────────
# SETTINGS
# ─────────────────────────────────────────────
def _condition_parts(setting: str) -> frozenset[str]:
    """The setting parts that name a condition rather than a quantity or a row identity
    ("English / overall", "formula"); `Mode=...` is identity, a quantity part is handled by
    `split_by_condition`. Mirrors `results_core.comparison_key`."""
    return frozenset(
        p.lower()
        for p in setting_parts(setting)
        if not parse_quantities(p) and p.split("=", 1)[0].strip().lower() not in IDENTITY_KEYS
    )


def setting_comparison_facts(rows: Sequence[ResultRow], settings: Sequence[str]) -> list[ResultFact]:
    """Rankings across settings for a setting condition ("which mode is best under 100 tokens?").
    For each quantity term among `settings`, rows of one (metric, dataset) are ranked together
    when their settings differ only in the quantities that meet the condition: "Vision
    Tokens=64; Text Tokens 600-700" and "Vision Tokens=100; Text Tokens 600-700" are compared,
    a different text-token range is a different comparison, and so is a different non-quantity
    part ("English / overall" never meets "Chinese / overall"; `Mode=` is identity and does not
    split). A group needs two settings."""
    facts: list[ResultFact] = []
    for term in settings:
        query = quantity_term(term)
        if not query:
            continue
        groups: dict[tuple, list[ResultRow]] = {}
        for r in rows:
            hits, others = split_by_condition(r.setting, query)
            if hits:
                groups.setdefault((r.metric, r.dataset, frozenset(others), _condition_parts(r.setting)), []).append(r)
        for (metric, dataset, *_), members in groups.items():
            if len({r.setting for r in members}) >= 2:
                facts.append(comparison_fact((metric, dataset, ""), members, across=repr(term)))
    return facts


# ─────────────────────────────────────────────
# ABLATION
# ─────────────────────────────────────────────
_NUM = re.compile(r"\d+(?:\.(\d+))?")


def _decimals(value: str) -> int | None:
    """Decimal places of the first number as printed; None for scientific notation."""
    if re.search(r"\d\s*(?:[eE][-+−]?\d|[·×x*]\s*10\s*\^)", value):
        return None
    m = _NUM.search(value)
    return len(m.group(1) or "") if m else 0


def _fmt(x: float, decimals: int | None) -> str:
    if decimals is None:
        return f"{x:+.3g}"
    out = f"{x:+.{decimals}f}"
    return "0" if float(out) == 0 else out


def ablation_change(full: ResultRow, ablated: ResultRow) -> dict | None:
    """The difference from the full to the ablated value, computed here. None when either
    value is not a number. `relative` (in %) only when the full value is non-zero and both
    have the same sign. Rounded to the printed precision of the more precise value."""
    a, b = full.number, ablated.number
    if a is None or b is None:
        return None
    da, db = _decimals(full.value), _decimals(ablated.value)
    decimals = None if da is None or db is None else max(da, db)
    delta = b - a
    delta = round(delta, decimals) if decimals is not None else delta
    relative = round((b - a) / abs(a) * 100, 1) if a != 0 and a * b >= 0 else None
    direction = _direction([full, ablated])
    if delta == 0:
        effect = "unchanged"
    elif direction is None:
        effect = None
    else:
        effect = "worse" if (delta < 0) == (direction == "higher") else "better"
    return {
        "full": a,
        "ablated": b,
        "absolute": delta,
        "absolute_text": _fmt(delta, decimals),
        "relative": relative,
        "relative_text": None if relative is None else f"{relative:+.1f}%",
        "direction": direction,
        "effect": effect,
    }


def _match(term: str, row: ResultRow) -> int:
    """2 when the term names the row's model or setting exactly, 1 as a substring, else 0."""
    t = normalise_term(term)
    fields = [normalise_term(row.model), normalise_term(row.setting)]
    if t in fields:
        return 2
    return 1 if any(t and t in f for f in fields) else 0


def _desc(row: ResultRow, other: ResultRow) -> str:
    """The row's model, with its setting when the pair's settings differ."""
    return row.model + (f" [{row.setting}]" if row.setting and row.setting != other.setting else "")


def _ablation_conditions(setting: str) -> frozenset:
    """Normalize complete condition clauses, preserving split, shots and budget."""
    out: list[Any] = []
    for part in setting_parts(setting):
        normalized = re.sub(r"(?<=\d)-(?=[a-z])", " ", part.casefold())
        quantities = parse_quantities(normalized)
        if quantities:
            words = re.findall(r"[a-z][a-z_]*", normalized)
            for quantity in quantities:
                unit = quantity.quantity or ""
                for start in range(len(words)):
                    for end in range(len(words), start, -1):
                        if "".join(words[start:end]) == unit:
                            words[start:end] = []
                            break
            out.append((tuple(quantities), tuple(words)))
        else:
            out.append(normalise_term(normalized))
    return frozenset(out)


def ablation_compatible(full: ResultRow, ablated: ResultRow) -> bool:
    if any(normalise_term(r.setting) in ("", "unknown", "na", "n/a", "unspecified") for r in (full, ablated)):
        return False
    if (normalise_term(full.metric), normalise_term(full.dataset)) != (
        normalise_term(ablated.metric),
        normalise_term(ablated.dataset),
    ):
        return False
    if result_unit(full) is None or result_unit(full) != result_unit(ablated):
        return False
    a, b = _ablation_conditions(full.setting), _ablation_conditions(ablated.setting)
    if a == b:
        return True
    if normalise_term(full.model) != normalise_term(ablated.model):
        return False

    def component(part: str) -> tuple[str, str] | None:
        part = part.casefold().strip()
        if part in ("full", "baseline"):
            return "full", ""
        if re.search(r"\d|\b(?:shots?|splits?|tokens?|budget|train|test|dev|validation|learning|rate)\b", part):
            return None
        match = re.fullmatch(r"(w/o|without|no|w/|with)\s+([a-z][a-z _-]*)", part)
        return (
            (("without" if match[1] in ("w/o", "without", "no") else "with"), normalise_term(match[2]))
            if match
            else None
        )

    # Only one recognizable component clause may change. Every other condition survives.
    parts_a = {next(iter(_ablation_conditions(p))): p for p in setting_parts(full.setting)}
    parts_b = {next(iter(_ablation_conditions(p))): p for p in setting_parts(ablated.setting)}
    changed_a = [parts_a[k] for k in parts_a.keys() - parts_b.keys()]
    changed_b = [parts_b[k] for k in parts_b.keys() - parts_a.keys()]
    if len(changed_a) > 1 or len(changed_b) != 1:
        return False
    ca = component(changed_a[0]) if changed_a else ("full", "")
    cb = component(changed_b[0])
    if changed_a and not ca and changed_b[0].casefold().startswith(changed_a[0].casefold()):
        # "Method PaperTalker" → "Method PaperTalker (w/o Cursor)": the variant is the part plus a removal
        ca, cb = ("full", ""), component(changed_b[0][len(changed_a[0]) :].strip().strip("()[] "))
    return bool(ca and cb and cb[0] == "without" and (ca[0] == "full" or ca == ("with", cb[1])))


def ablation_fact(full: ResultRow, ablated: ResultRow) -> ResultFact | None:
    if not ablation_compatible(full, ablated):
        return None
    change = ablation_change(full, ablated)
    if change is None:
        return None
    setting = full.setting if full.setting == ablated.setting else ""
    what = _what(full.metric, full.dataset, setting)
    text = (
        f"Ablation (computed) on {what}: from {_desc(full, ablated)} ({full.value}) "
        f"to {_desc(ablated, full)} ({ablated.value}), a change of {change['absolute_text']}"
    )
    if change["relative_text"]:
        text += f" ({change['relative_text']} relative)"
    if change["effect"] == "unchanged":
        text += "; the score is unchanged"
    elif change["effect"]:
        text += f"; {change['direction']} is better, so the ablated variant is {change['effect']}"
    data = {
        "metric": full.metric,
        "dataset": full.dataset,
        "setting_full": full.setting,
        "setting_ablated": ablated.setting,
        "model_full": full.model,
        "model_ablated": ablated.model,
        "value_full": full.value,
        "value_ablated": ablated.value,
        **{k: change[k] for k in ("absolute", "relative", "direction", "effect")},
    }
    return ResultFact("ablation", text + "." + _conflict_tail([full, ablated]), [full, ablated], data)


_REMOVAL = re.compile(r"\s*[(\[]?\s*(?:w/o|without|no)\s+[^()\[\];]+[)\]]?\s*$", re.IGNORECASE)


def inferred_ablation(rows: Sequence[ResultRow]) -> tuple[str, str] | None:
    """(full, ablated) names read off the rows when the plan typed a question `ablation` but named
    neither ("How much does the cursor improve accuracy in the cursor ablation?"): a model or setting
    part that ends in a removal ("PaperTalker (w/o Cursor)") whose text without it is another row's
    model or setting part. None when no such pair exists."""
    names = {normalise_term(r.model) for r in rows} | {
        normalise_term(p) for r in rows for p in setting_parts(r.setting)
    }
    for r in rows:
        for text in (r.model, *setting_parts(r.setting)):
            base = _REMOVAL.sub("", text).strip()
            if base and base != text.strip() and normalise_term(base) in names:
                return base, text.strip()
    return None


def ablation_pairs(rows: Sequence[ResultRow], full: str, ablated: str) -> list[tuple[ResultRow, ResultRow]]:
    """(full row, ablated row) pairs in the same (metric, dataset). A row is the ablated
    variant when the ablated name matches it at least as well as the full name (the ablated
    name often contains the full one: "FooNet" / "FooNet w/o MoE"). Each ablated row is
    paired with the best-matching full row of the same setting, else of any setting; ties go
    to the full row of the same model."""
    by_md: dict[tuple[str, str], tuple[list, list]] = {}
    for r in rows:
        s_full, s_abl = _match(full, r), _match(ablated, r)
        fulls, abls = by_md.setdefault((r.metric, r.dataset), ([], []))
        if s_abl and s_abl >= s_full:
            abls.append(r)
        elif s_full:
            fulls.append((s_full, r))
    pairs = []
    for fulls, abls in by_md.values():
        for a in abls:
            cands = [c for c in fulls if ablation_compatible(c[1], a)]
            if cands:
                # best name match first; on a tie, the same model (a variant printed in the setting)
                pairs.append((max(cands, key=lambda c: (c[0], c[1].model == a.model))[1], a))
    return pairs


# ─────────────────────────────────────────────
# VALUE ANCHORS: the row a quoted number identifies
# ─────────────────────────────────────────────
# "Which harness scored 53.7 on Terminal-Bench 4, and what timeout does it hardcode?" names the row by
# its value. The plan cannot know the harness, so the dependent part searched for "the harness" (or a
# guessed name) and missed the passage about mini-swe-agent. The table row holding 53.7 names it.
MAX_ANCHORS = 2
_QUOTED_VALUE = re.compile(r"(?<![\w.,/-])(\d+\.\d+)(?![\w.%-]?\d|[\w-])")
_NOT_A_VALUE = re.compile(
    r"(?:table|tab\.|section|sec\.|figure|fig\.|appendix|eq\.|equation|version|v)\s*$", re.IGNORECASE
)


def quoted_values(question: str) -> list[Decimal]:
    """The decimal numbers a question quotes as results ("scored 53.7", "88.55 ImageNet accuracy"), not
    the numbers of a name ("Section 4.1", "GPT-4", "Terminal-Bench 4"). Integers are left out: they
    are mostly counts and names."""
    out: list[Decimal] = []
    for m in _QUOTED_VALUE.finditer(question or ""):
        if not _NOT_A_VALUE.search(question[: m.start()]) and (v := Decimal(m.group(1))) not in out:
            out.append(v)
    return out


def anchor_rows(pool: Sequence[ResultRow], values: Sequence[Decimal], models: Sequence[str]) -> list[ResultRow]:
    """The rows of `pool` whose value is one the question quotes; when several match, those whose model
    or setting a planned model name appears in ("53.7 ... with GPT-6-astra"). At most `MAX_ANCHORS`."""
    hits = [r for r in pool if (q := parse_result_quantity(r.value)) is not None and q.mean in values]
    terms = [normalise_term(m) for m in models if normalise_term(m)]
    if len(hits) > 1 and terms:
        named = [r for r in hits if any(t in normalise_term(f"{r.model} {r.setting}") for t in terms)]
        hits = named or hits
    return hits[:MAX_ANCHORS]


def value_anchors(driver, slots: dict[str, list[str]], question: str) -> list[ResultRow]:
    """`anchor_rows` over the rows of the planned metric and dataset (dataset alone, then metric alone,
    when both together match nothing: the plan's "RTE (Val. Acc./%)" is the row's "accuracy" on RTE).
    [] without a quoted value or with neither a metric nor a dataset to read by."""
    in_names = " ".join(t for k in ("models", "metrics", "datasets", "settings") for t in slots.get(k, []))
    values = [v for v in quoted_values(question) if v not in quoted_values(in_names)]  # "OSWorld 2.1" is a name
    metrics, datasets, tables = slots["metrics"], slots["datasets"], slots["tables"]
    if not values or not (metrics or datasets):
        return []
    reads = [(metrics, datasets), (metrics if not datasets else [], datasets)]
    if metrics and datasets:
        reads += [([], datasets), (metrics, [])]
    for metric, dataset in reads:
        if metric or dataset:
            hits = anchor_rows(
                _lookup(driver, False, metric=metric, dataset=dataset, table=tables), values, slots["models"]
            )
            if hits:
                return hits
    return []


def anchor_fact(row: ResultRow) -> ResultFact:
    return ResultFact("row", f"Row holding the value the question quotes (found by code): {row_text(row)}", [row])


def anchored_parts(parts: Sequence[str], anchors: Sequence[ResultRow], models: Sequence[str]) -> list[str]:
    """The plan's sub-questions with the anchored row named in each part that does not name it yet: a
    planned model name the anchors contradict is replaced by the anchor's (one anchor only), otherwise
    the anchor is appended in brackets. Unchanged without anchors."""
    if not anchors:
        return list(parts)
    names = list(dict.fromkeys(a.model for a in anchors))
    label = "; ".join(f"{a.model} ({a.setting})" if a.setting else a.model for a in anchors)
    out = []
    for part in parts:
        if any(normalise_term(n) in normalise_term(part) for n in names):
            out.append(part)
            continue
        wrong = [
            m
            for m in models
            if m
            and m.lower() in part.lower()
            and not any(normalise_term(m) in normalise_term(f"{a.model} {a.setting}") for a in anchors)
        ]
        if wrong and len(names) == 1:
            at = part.lower().index(wrong[0].lower())
            out.append(part[:at] + names[0] + part[at + len(wrong[0]) :])
        else:
            out.append(f"{part} ({label})")
    return out


# ─────────────────────────────────────────────
# ROUTING
# ─────────────────────────────────────────────
def question_tables(plan: Any, question: str = "") -> list[str]:
    """The tables a question names, in its words or in the plan's slots ("Table 6")."""
    return _plan_slots(plan, question)["tables"] if plan is not None else tables_in(question)


def _plan_slots(plan: Any, question: str = "") -> dict[str, list[str]]:
    """The plan's usable slot terms, with every term that only names a table ("Table 4") moved from
    its slot to `tables`, plus the tables the question itself names."""
    slots = {k: slot_terms(getattr(plan, k, None), k) for k in ("models", "metrics", "datasets", "settings")}
    tables: list[str] = []
    for k, terms in slots.items():
        slots[k] = [t for t in terms if not table_label(t)]
        tables += [table_label(t) for t in terms if table_label(t)]
    slots["tables"] = list(dict.fromkeys(tables + tables_in(question)))
    slots["exclude"] = slot_terms(getattr(plan, "exclude", None), "exclude")
    return slots


def _lookup(driver, variants_exact: bool = False, **filters: list[str]) -> list[ResultRow]:
    """results_lookup with the non-empty filters; [] when there is nothing to filter on
    (an unfiltered lookup would return the whole results table)."""
    filters = {k: v for k, v in filters.items() if v}
    if not filters:
        return []
    return results_lookup(driver, limit=LOOKUP_LIMIT, variants_exact=variants_exact, **filters)


def _union(*lists: Sequence[ResultRow]) -> list[ResultRow]:
    seen: set[tuple] = set()
    out = []
    for r in (r for rows in lists for r in rows):
        key = (r.model, r.metric, r.dataset, r.setting, r.value, r.table)
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def _cap(computed: list[ResultFact], rows: Sequence[ResultRow]) -> list[ResultFact]:
    return computed[:MAX_COMPUTED_FACTS] + lookup_facts(list(rows)[:MAX_RESULT_ROWS])


def route_question(driver, plan: Any, enabled: bool | None = None, question: str = "") -> RouteResult:
    """The `[R#]` evidence for a planned question. No LLM call; a handful of Cypher reads.
    Anything but a lookup / comparison / ablation with usable slots and matching rows, or a
    Neo4j error, returns a RouteResult without facts: the chat then takes today's path.
    `question` adds the tables it names ("Table 4") to the plan's."""
    qtype = getattr(plan, "question_type", None) or "factual"
    enabled = routing_enabled() if enabled is None else enabled
    result = RouteResult(qtype, DEFAULT_ROUTE, enabled=enabled)
    if not enabled or plan is None or driver is None:
        return result
    slots = _plan_slots(plan, question)
    try:  # every question type: a factual "what was the run that scored 85.2 initialised from?" too
        result.anchors = value_anchors(driver, slots, question)
    except Exception as e:  # Neo4j down or a schema surprise: no anchors
        _log.warning(f"   value anchors failed ({str(e)[:160]})")
    if qtype not in ROUTED_TYPES:
        return result
    ab = getattr(plan, "ablation", None)
    full, ablated = (slot_terms([getattr(ab, "full", "")]), slot_terms([getattr(ab, "ablated", "")]))
    try:
        if qtype == "ablation" and full and ablated:
            return _route_ablation(driver, result, slots, full[0], ablated[0])
        named = {"model": slots["models"], "metric": slots["metrics"], "dataset": slots["datasets"]}
        # A base name planned next to its variant asks for those two rows (results_lookup)
        rows = _lookup(driver, True, **named, setting=slots["settings"])
        relaxed = ""
        if not rows and any(named.values()) and (slots["settings"] or slots["datasets"]):
            # The plan words a setting its own way ("gender as sensitive attribute" for a stored
            # "DP; GENDER"): a second read without it, every row keeping its own setting. A table
            # that names no dataset (ensemble Table 4) needs a third read without the dataset too.
            if slots["settings"]:
                rows, relaxed = _lookup(driver, True, **named), "settings"
            if not rows and slots["datasets"] and (slots["models"] or slots["metrics"]):
                rows, relaxed = _lookup(driver, True, model=slots["models"], metric=slots["metrics"]), "datasets"
        if qtype == "ablation" and rows and (pair := inferred_ablation(rows)):
            return _route_ablation(driver, result, slots, *pair)
        table_groups = (
            _table_groups(driver, slots["tables"], slots["metrics"], slots["datasets"]) if qtype == "comparison" else {}
        )
        agreement = agreement_facts(driver, slots["models"], slots["metrics"], slots["datasets"])
        whole = whole_groups(driver, rows, named) if qtype == "comparison" and not relaxed else {}
    except Exception as e:  # Neo4j down or a schema surprise: answer the old way
        _log.warning(f"   results lookup failed ({str(e)[:160]}); default route")
        return result
    if relaxed and table_groups:  # the table the question names answers it; a relaxed read's other tables do not
        named_tables = {normalise_term(t) for t in slots["tables"]}
        rows = [r for r in rows if {normalise_term(t) for t in [r.table, *r.value_tables]} & named_tables]
    result.rows_found = len(rows)
    if not rows and not table_groups and not agreement and not result.anchors:
        return result
    if relaxed and rows:
        dropped = slots["settings"] + (slots["datasets"] if relaxed == "datasets" else [])
        result.note = (
            f"No results row matched the terms {', '.join(map(repr, dropped))}, so these rows cover every "
            f"{'setting and dataset' if relaxed == 'datasets' else 'setting'} of the named "
            f"{'models and metrics' if relaxed == 'datasets' else 'models, metrics and datasets'}. Use only the "
            "rows whose own setting and dataset are the ones the question asks about; if none is, say so."
        )
    result.route = "comparison" if qtype == "comparison" else "lookup"
    gaps = [f for r in rows if (f := table_gap_fact(r))][:MAX_TABLE_GAPS]
    computed: list[ResultFact] = [anchor_fact(r) for r in result.anchors] + agreement + gaps
    if qtype == "comparison":  # rankings across the settings that meet a condition first: they answer "which mode"
        groups = {**{k: m for k, m in group_rows(rows).items()}, **whole, **table_groups}
        leads = lead_facts([m for m in groups.values() if len(m) >= 2], slots["models"], slots["exclude"])
        ranked = [comparison_fact(k, list(m)) for k, m in {**table_groups, **whole}.items() if len(m) >= 2]
        changes = rank_change_facts([m for m in groups.values() if len(m) >= MIN_SHARED_RANKED])
        computed += (
            leads + changes + setting_comparison_facts(rows, slots["settings"]) + ranked + comparison_facts(rows)
        )
    result.facts = _cap(_distinct(computed), rows)
    return result


MAX_TABLE_GAPS = 3  # "difference between tables" lines


def _distinct(facts: Sequence[ResultFact]) -> list[ResultFact]:
    """Facts without a repeat of the same line (a table's ranking that is also a whole group's)."""
    seen: set[str] = set()
    out = []
    for f in facts:
        if f.text not in seen:
            seen.add(f.text)
            out.append(f)
    return out


def _table_groups(
    driver, tables: Sequence[str], metrics: Sequence[str], datasets: Sequence[str] = ()
) -> dict[tuple[str, str, str], list[ResultRow]]:
    """Every comparison of the tables the question names ("Table 4"), for its metrics when it names
    any: "which domain shows STAIR's largest lead in Table 4?" needs every row of the table, not
    only the named model's. A planned metric the table does not print ("runtime" for freehand Table 2's
    "Time") reads the whole table and keeps the metrics whose name contains, or is contained in, a
    planned one (all of them when none does). Rows of the planned datasets only, when the table has
    any. {} when no table is named."""
    if not tables:
        return {}
    rows = _lookup(driver, False, table=list(tables), metric=list(metrics))
    if not rows and metrics:
        rows = _lookup(driver, False, table=list(tables))
        terms = [normalise_term(m) for m in metrics if normalise_term(m)]
        near = [r for r in rows if any(t in normalise_term(r.metric) or normalise_term(r.metric) in t for t in terms)]
        rows = near or rows
    wanted = [normalise_term(d) for d in datasets if normalise_term(d)]
    mine = [r for r in rows if any(w in normalise_term(r.dataset) for w in wanted)]
    return dict(group_rows(mine or rows))


def whole_groups(
    driver, rows: Sequence[ResultRow], named: dict[str, list[str]]
) -> dict[tuple[str, str, str], list[ResultRow]]:
    """Every row of each comparison the named models take part in. "By how much does
    Transformer (big) beat the best earlier model?" names only the Transformer, so a ranking of the
    named rows alone (big > base) hides the row the question is about (MoE, Attention Table 2). One
    more read, by metric and dataset only; a group is kept when it has rows the named lookup did not
    return. {} without named models, or with neither a metric nor a dataset to scope by."""
    if not named.get("model") or not (named.get("metric") or named.get("dataset")):
        return {}
    wanted = group_rows(rows)
    wider = _lookup(driver, False, metric=named.get("metric") or [], dataset=named.get("dataset") or [])
    return {k: m for k, m in group_rows(wider).items() if k in wanted and len(m) > len(wanted[k])}


def whole_group_facts(driver, rows: Sequence[ResultRow], named: dict[str, list[str]]) -> list[ResultFact]:
    """`whole_groups` as rankings."""
    return [comparison_fact(k, list(m)) for k, m in whole_groups(driver, rows, named).items()]


def _route_ablation(driver, result: RouteResult, slots: dict, full: str, ablated: str) -> RouteResult:
    """The variant names are looked for among the models first, then among the settings
    (an ablation table may print "w/o MoE" in either place)."""
    common = {"metric": slots["metrics"], "dataset": slots["datasets"]}
    rows = _lookup(driver, model=[full, ablated], setting=slots["settings"], **common)
    pairs = ablation_pairs(rows, full, ablated)
    if not pairs:
        rows = _union(rows, _lookup(driver, setting=[full, ablated], model=slots["models"], **common))
        pairs = ablation_pairs(rows, full, ablated)
    result.rows_found = len(rows)
    if not rows:
        return result
    result.route = "ablation"
    computed = [f for f in (ablation_fact(a, b) for a, b in pairs) if f]
    if not computed:
        result.note = (
            f"No numeric full/ablated pair ({full!r} vs {ablated!r}) shares a metric and dataset in the "
            "results tables with compatible experimental conditions, so no difference was computed. "
            "Report separate rows and conditions."
        )
    in_pairs = {id(r) for f in computed for r in f.rows}
    ordered = [r for r in rows if id(r) in in_pairs] + [r for r in rows if id(r) not in in_pairs]
    result.facts = _cap(computed, ordered)
    return result


def validate_computed_fact(fact: ResultFact) -> bool:
    """Recompute a derived assertion from its input rows before admitting verification."""
    if fact.kind == "row":
        return True
    if fact.kind == "tables":  # the two values are the split, not a dispute: check the rest
        if len(fact.rows) != 1 or disputed(fact.rows[0]) or not fact.rows[0].source_chunks:
            return False
        expected = table_gap_fact(fact.rows[0])
        return bool(expected and expected.data == fact.data and expected.text == fact.text)
    if not fact.rows or any(r.conflicts or not r.source_chunks for r in fact.rows):
        return False
    if fact.kind == "agreement":
        expected = agreement_fact(fact.data.get("model", ""), fact.data.get("datasets", []), fact.rows)
        return bool(expected and expected.data == fact.data and expected.text == fact.text)
    if fact.kind == "rank_change":
        split = fact.data.get("split", 0)
        expected = rank_change_fact(fact.rows[:split], fact.rows[split:]) if isinstance(split, int) else None
        return bool(expected and expected.data == fact.data and expected.text == fact.text)
    if fact.kind == "lead":
        groups = [list(m) for m in group_rows(fact.rows).values()]
        expected = lead_fact(
            fact.data.get("model", ""), fact.data.get("named", []), fact.data.get("exclude", []), groups
        )
        return bool(expected and expected.data == fact.data and expected.text == fact.text)
    if fact.kind == "ablation" and len(fact.rows) == 2:
        if not isinstance(fact.data.get("absolute"), (int, float, Decimal)) or (
            fact.data.get("relative") is not None and not isinstance(fact.data["relative"], (int, float, Decimal))
        ):
            return False
        quantities = [parse_result_quantity(row.value) for row in fact.rows]
        if any(q is None for q in quantities):
            return False
        a, b = quantities
        if a is None or b is None:
            return False
        precision = max(len(q.mean.as_tuple().digits) + abs(int(q.mean.as_tuple().exponent)) for q in (a, b)) + 8
        if precision > 10000:
            return False
        with localcontext() as ctx:
            ctx.prec = max(28, precision)
            difference = b.mean - a.mean
            decimals = [_decimals(row.value) for row in fact.rows]
            if all(d is not None for d in decimals):
                difference = round(difference, max(d for d in decimals if d is not None))
            if Decimal(str(fact.data.get("absolute"))) != difference:
                return False
            relative = round((b.mean - a.mean) / abs(a.mean) * 100, 1) if a.mean and a.mean * b.mean >= 0 else None
            if (Decimal(str(fact.data["relative"])) if fact.data.get("relative") is not None else None) != relative:
                return False
        expected = ablation_fact(*fact.rows)
    elif fact.kind == "comparison":
        for row in fact.rows:
            quantity = parse_result_quantity(row.value)
            if quantity is None or row.number is None or quantity.mean != Decimal(str(row.number)):
                return False
        expected = comparison_fact(
            (fact.data.get("metric", ""), fact.data.get("dataset", ""), fact.data.get("setting", "")),
            fact.rows,
            across=fact.data.get("across", ""),
        )
    else:
        return False
    return bool(expected and expected.data == fact.data and expected.text == fact.text)
