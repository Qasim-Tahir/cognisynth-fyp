"""
Comparison facts (FYP-129): the result rows behind a field's `[G#]` comparison lines, grouped by
experiment, and how each of the main system's rows stands against the other rows, computed here.

No LLM and no Neo4j. The rows are read back from the lines `summarize_v2.comparison_tables` printed
(one experiment per line, the main system's rows in bold), so a saved run's evidence replays exactly
what the live run saw. `results_core.align_rows` groups them, so a paper's modes meet the baselines of
one benchmark column, and `results_core.comparison_direction` says which way is better. A group with an
unknown or mixed direction, or with conflicting values for one row, gives no relation.

`summarize_v2.comparison_report` binds an answer's comparison words to these rows; `comparison_prompt`
gives the writer the relations as fixed statements. Design: docs/design/comparison_facts.md.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache

from results_core import align_rows, comparison_direction, parse_number, rank_rows, split_row_identity

COMPARISON_FIELDS = ("results", "comparisons")  # the fields whose evidence gets comparison lines
PROMPT_MAX_GROUPS = 4
PROMPT_MAX_CHARS = 2400

# "[G2] edit distance on OmniDocBench [English / overall] (lower is better) (p.11): **A: 0.1** | B: 0.2"
_NOTES = {
    " (higher is better)": "yes",
    " (lower is better)": "no",
    " (direction unknown; rows not ranked)": "unknown",
    " (rows disagree on direction; not ranked)": "mixed",
}
_LINE = re.compile(
    r"^\[(?P<eid>G\d+)\]\s*(?P<head>.+?)(?P<note>"
    + "|".join(re.escape(n) for n in _NOTES)
    + r")(?: \(p\.[\d, ]+\))?: (?P<rows>.+ \| .+)$",
    re.M,
)
_HEAD = re.compile(r"^(?P<what>.*?)(?: \[(?P<condition>[^\[\]]*)\])?$")
_NAMED = re.compile(r"^(?P<model>.*?) \[(?P<identity>[^\[\]]*)\]$")


@dataclass
class Group:
    """One experiment: (metric, dataset, condition) and its rows, each a dict with `model`, `identity`,
    `value`, `number`, `primary` and `eid`."""

    eids: list[str]
    metric: str
    dataset: str
    condition: str
    direction: str | None  # "higher" / "lower"; None when unknown or the rows disagree
    rows: list[dict]
    conflicts: list[str] = field(default_factory=list)  # "<row>: <value> | <value>"

    def rows_valued(self, value: float) -> list[dict]:
        return [r for r in self.rows if r["number"] is not None and same(r["number"], value)]

    @property
    def others(self) -> list[dict]:
        return [r for r in self.rows if not r["primary"] and r["number"] is not None]

    def conflicted(self, row: dict) -> bool:
        return any(c.startswith(row_label(row) + ":") for c in self.conflicts)


def same(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=0.0, abs_tol=1e-9)


def _rows_of_line(m: re.Match) -> list[dict]:
    head = _HEAD.match(m.group("head"))
    what, condition = head.group("what"), head.group("condition") or ""  # type: ignore[union-attr]
    metric, _, dataset = what.partition(" on ")
    rows = []
    for part in m.group("rows").split(" | "):
        primary = part.startswith("**") and part.endswith("**")
        name, sep, value = part.strip("*").rpartition(": ")
        if not sep or not name:
            return []  # a part that is not "name: value": the line cannot be read safely
        named = _NAMED.match(name)
        model, identity = (named.group("model"), named.group("identity")) if named else (name, "")
        rows.append(
            {
                "model": model,
                "metric": metric,
                "dataset": dataset,
                # as kg_v2 stores it: the experiment's condition, then the row's own parts
                "setting": "; ".join(p for p in (condition, identity) if p),
                "row_setting": identity,
                "value": value,
                "hib": _NOTES[m.group("note")],
                "identity": identity,
                "number": parse_number(value),
                "primary": primary,
                "eid": m.group("eid"),
            }
        )
    return rows


def comparison_groups(evidence: str) -> list[Group]:
    """The experiments the evidence's comparison lines print, in evidence order."""
    rows = [r for m in _LINE.finditer(evidence or "") for r in _rows_of_line(m)]
    groups = []
    for (metric, dataset, condition), members in align_rows(rows).items():
        hib = "mixed" if any(r["hib"] == "mixed" for r in members) else comparison_direction(members)
        seen: dict[str, set[float]] = {}
        for r in members:
            if r["number"] is not None:
                seen.setdefault(row_label(r), set()).add(r["number"])
        conflicts = [
            f"{label}: " + " | ".join(f"{v:g}" for v in sorted(vals)) for label, vals in seen.items() if len(vals) > 1
        ]
        groups.append(
            Group(
                eids=list(dict.fromkeys(r["eid"] for r in members)),
                metric=metric,
                dataset=dataset,
                condition=condition,
                direction={"yes": "higher", "no": "lower"}.get(hib),
                rows=members,
                conflicts=conflicts,
            )
        )
    return groups


# ── Names ───────────────────────────────────────────────────────────────────
def row_label(row: dict) -> str:
    return row["model"] + (f" [{row['identity']}]" if row["identity"] else "")


def base_name(name: str) -> str:
    """'dots.ocr †200dpi' → 'dots.ocr'; 'Gundam-M †200dpi' → 'Gundam-M'."""
    return re.split(r"\s*[†(\[]", name, maxsplit=1)[0].strip()


def mode_name(row: dict) -> str:
    """The row's mode as the answer would name it ('Base' for `Mode=Base`), or ''."""
    for part in split_row_identity(row)[1]:
        key, _, value = part.partition("=")
        if key.strip().lower() == "mode":
            return base_name(value)
    return ""


def row_names(row: dict) -> list[str]:
    """How an answer may name the row: its model, and its mode for a row that has one."""
    return [n for n in dict.fromkeys((base_name(row["model"]), mode_name(row))) if n]


@lru_cache(maxsize=512)
def _name_rx(name: str) -> re.Pattern[str] | None:
    toks = re.findall(r"[a-z0-9]+", name.lower())
    if not toks:
        return None
    return re.compile(r"(?<![a-z0-9])" + r"[\W_]*".join(map(re.escape, toks)) + r"(?![a-z0-9])", re.I)


def name_spans(text: str, name: str) -> list[tuple[int, int]]:
    rx = _name_rx(name)
    return [m.span() for m in rx.finditer(text)] if rx else []


def named_rows(rows: Sequence[dict], text: str) -> list[dict]:
    """The rows the text names. A mode is the more specific name: when the text names a mode ("Small"), only
    rows of a named mode count, not every row of the model it also names ("DeepSeek-OCR Small")."""

    def specific(hits: list[tuple[dict, tuple[int, int]]]) -> list[dict]:
        # A name inside a longer matched name is not a separate mention ("Gundam" in "Gundam-M").
        matched = [row for row, (a, b) in hits if not any(x <= a and b <= y and (x, y) != (a, b) for _, (x, y) in hits)]
        return [row for row in rows if any(row is match for match in matched)]

    by_mode = specific([(r, span) for r in rows if mode_name(r) for span in name_spans(text, mode_name(r))])
    return by_mode or specific([(r, span) for r in rows for span in name_spans(text, base_name(r["model"]))])


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def pick_groups(groups: Sequence[Group], sentence: str, universe: Sequence[Group] = ()) -> list[Group]:
    """Narrow candidate experiments by what the sentence names: first the condition ("Chinese / overall"),
    then the dataset, then the metric. When the sentence names one of these for some experiment of the
    evidence (`universe`) but for none of the candidates, the value is not where the sentence puts it:
    no candidate is left. A part the sentence does not name does not filter."""
    words = _words(sentence)

    def named(g: Group, part: str) -> bool:
        w = _words(getattr(g, part))
        return bool(w) and w <= words

    out = list(groups)
    for part in ("condition", "dataset", "metric"):
        hits = [g for g in out if named(g, part)]
        if hits:
            out = hits
        elif any(named(g, part) for g in universe):
            return []
    return out


_VALUE_AFTER = re.compile(r"[^\d;]{0,25}?(\d+(?:\.\d+)?)")


def antecedents(group: Group, text: str) -> list[dict] | None:
    """The other rows a sentence named before "those baselines" (`text` is the sentence up to there), or
    None when that is unclear: no row named, or a name that fits several rows and no printed value
    tells them apart, or a printed value that is not the row's."""
    found: list[dict] = []
    by_name: dict[str, list[dict]] = {}
    for r in group.others:
        by_name.setdefault(base_name(r["model"]).lower(), []).append(r)
    for name, rows in by_name.items():
        spans = name_spans(text, name)
        if not spans:
            continue
        for _, end in spans:
            m = _VALUE_AFTER.match(text, end)
            printed = float(m.group(1)) if m else None
            fits = [r for r in rows if printed is None or same(r["number"], printed)]
            if len(fits) != 1:
                return None
            found.append(fits[0])
    return list({id(r): r for r in found}.values()) or None


# ── Relations ───────────────────────────────────────────────────────────────
def relation(a: float, b: float, direction: str) -> str:
    """'better' / 'worse' / 'tie' for value a against value b."""
    if same(a, b):
        return "tie"
    return "better" if (a > b) == (direction == "higher") else "worse"


def _short(row: dict) -> str:
    return f"{row['model']} ({row['value']})"


def _primary_label(row: dict) -> str:
    mode = mode_name(row)
    return row["model"] + (f" {mode}" if mode else f" [{row['identity']}]" if row["identity"] else "")


def group_facts(group: Group) -> list[str]:
    """One line per main-system row: which other rows it beats, trails or ties."""
    others = [r for r in group.others if not group.conflicted(r)]
    mine = [r for r in group.rows if r["primary"] and r["number"] is not None and not group.conflicted(r)]
    if group.direction is None or not others or not mine:
        return []
    lines = []
    for p in rank_rows(mine, "yes" if group.direction == "higher" else "no"):
        rel = {"better": [], "worse": [], "tie": []}  # type: dict[str, list[dict]]
        for o in rank_rows(others, "yes" if group.direction == "higher" else "no"):
            rel[relation(p["number"], o["number"], group.direction)].append(o)
        n = len(others)
        if len(rel["better"]) == n:
            text = f"better than all {n} other rows of this line"
        elif len(rel["worse"]) == n:
            text = f"worse than all {n} other rows of this line"
        else:
            parts = []
            if rel["worse"] and (len(rel["worse"]) <= len(rel["better"]) or not rel["better"]):
                parts.append("worse than " + ", ".join(map(_short, rel["worse"])))
                if rel["better"]:
                    parts.append(f"better than the other {len(rel['better'])}")
            else:
                parts.append("better than " + ", ".join(map(_short, rel["better"])))
                if rel["worse"]:
                    parts.append(f"worse than the other {len(rel['worse'])}")
            if rel["tie"]:
                parts.append("equal to " + ", ".join(map(_short, rel["tie"])))
            text = "; ".join(parts)
        lines.append(f"- {_primary_label(p)} ({p['value']}): {text}")
    return lines


def comparison_prompt(
    groups: Sequence[Group], max_groups: int = PROMPT_MAX_GROUPS, max_chars: int = PROMPT_MAX_CHARS
) -> str:
    """The COMPARISON FACTS block for the writer prompt ("" when no experiment has a known direction, a
    main-system row and another row)."""
    blocks: list[str] = []
    size = 0
    for g in groups:
        facts = group_facts(g)
        if not facts:
            continue
        head = (
            f"[{']['.join(g.eids)}] {g.metric}"
            + (f" on {g.dataset}" if g.dataset else "")
            + (f" [{g.condition}]" if g.condition else "")
            + f", {g.direction} is better:"
        )
        block = "\n".join([head, *facts])
        if blocks and size + len(block) > max_chars:
            break
        blocks.append(block)
        size += len(block)
        if len(blocks) == max_groups:
            break
    if not blocks:
        return ""
    return "\n".join(
        [
            "COMPARISON FACTS (computed from the result rows above; each compares a row of the main system "
            "with the other rows of the same metric, dataset and condition)",
            *blocks,
            "Every better / worse / higher / lower / beats / trails / comparable word must agree with these "
            'facts. Compare only rows of one experiment. Name the rows you compare; write "the baselines" '
            "only for a fact that holds against all other rows of the line.",
        ]
    )
