"""Deterministic headline sampling with explicit scope and omission records.

Ranking is a reproducible selection policy, not a scientific importance score.
No values, model aliases, units or experimental equivalences are inferred.
"""

from __future__ import annotations

import json
import re

from pydantic import Field

from presentation_evidence import EvidenceBundle, Result, Schema
from results_core import parse_number


class SelectionDecision(Schema):
    policy: str = "representative-evidence-v1"
    selected_row_ids: list[str] = Field(default_factory=list)
    omitted_row_ids: list[str] = Field(default_factory=list)
    supporting_row_ids: list[str] | None = None
    rationale: list[str] = Field(default_factory=list)
    selected_scope: dict[str, str] = Field(default_factory=dict)
    omitted_scopes: list[dict[str, str]] = Field(default_factory=list)
    source_finding_ids: list[str] = Field(default_factory=list)
    omitted_finding_ids: list[str] = Field(default_factory=list)
    limitation: str = (
        "Metric/condition sampling is deterministic and bounded. Source-finding coverage records exact selected "
        "excerpts, not scientific centrality or numerical support. Final semantic review remains required."
    )


def stable_row_key(result: Result) -> str:
    """Only evidence meaning breaks ties; opaque row identifiers never rank it."""
    return json.dumps(
        {
            "table": result.table,
            "caption": result.caption,
            "row": result.row,
            "locations": [loc.model_dump() for loc in result.locations],
            "warnings": sorted(result.warnings),
        },
        sort_keys=True,
        ensure_ascii=False,
    )


def scope(result: Result) -> dict[str, str]:
    row = result.row
    return {
        "table": result.table,
        **{key: str(row.get(key, "")) for key in ("metric", "dataset", "group")},
        "condition_family": str(row.get("setting", "")).split(";")[0].strip(),
    }


def _primary(result: Result, primary: str) -> bool:
    def normal(value):
        return re.sub(r"[^a-z0-9]", "", value.casefold())

    name = normal(primary)
    return bool(name) and (
        normal(str(result.row.get("model", ""))).startswith(name) or name in normal(str(result.row.get("group", "")))
    )


def _proposed(result: Result) -> bool:
    """The printed label marks the authors' own method ("(proposed)", "Ours")."""
    return bool(re.search(r"\b(?:proposed|ours)\b", str(result.row.get("model", "")), re.I))


def _ablated(result: Result) -> bool:
    return bool(re.search(r"\bw/o\b|\bwithout\b|\bablat", str(result.row.get("model", "")), re.I))


def representative_rows(
    rows: list[Result], primary: str, limit: int = 3, *, preferred_values: set[float] | None = None
) -> list[Result]:
    """Keep a primary anchor and external comparators, or sample condition range.

    Comparator extremes cover printed values without calling either one a fair
    or strongest baseline. Configuration endpoints/median follow recorded numeric
    conditions, not output scores. Full conditions stay visible.
    """

    # A row labelled as the authors' method is theirs even when the primary name misses it, and it is the
    # anchor among several rows the primary name matches (every "Ensemble w/ ..." variant of "ensemble").
    def own(r):
        return _primary(r, primary) or _proposed(r)

    clean = [r for r in rows if not r.warnings or own(r)] or rows
    if len({str(r.row.get("model", "")) for r in rows}) > 1 and len({str(r.row.get("model", "")) for r in clean}) < 2:
        clean = rows
    preferred_values = preferred_values or set()
    ordered = sorted(
        clean,
        key=lambda r: (
            not own(r),
            _ablated(r),
            not _proposed(r),
            parse_number(r.row.get("value")) not in preferred_values,
            stable_row_key(r),
        ),
    )
    # Do not spend slide capacity repeating duplicate evidence meaning.
    unique = {stable_row_key(r): r for r in reversed(ordered)}
    ordered = [r for r in ordered if unique.pop(stable_row_key(r), None) is not None]
    if len(ordered) <= limit:
        return ordered
    labels = {str(r.row.get("model", "")) for r in ordered}
    if len(labels) > 1:
        anchor = ordered[0]
        external = [r for r in ordered if not own(r)]
        pool = external or [r for r in ordered if r.id != anchor.id]
        pool.sort(
            key=lambda r: (
                parse_number(r.row.get("value")) is None,
                parse_number(r.row.get("value")) or 0,
                stable_row_key(r),
            )
        )
        selected = [anchor]
        for candidate in [pool[0], pool[-1], *ordered]:
            if candidate.id not in {r.id for r in selected}:
                selected.append(candidate)
            if len(selected) == limit:
                break
        return selected

    def conditions(result):
        text = str(result.row.get("setting", ""))
        numbers = tuple(float(x) for x in re.findall(r"\d+(?:\.\d+)?", text))
        return numbers, text.casefold(), stable_row_key(result)

    ordered.sort(key=conditions)
    return [ordered[i] for i in (0, (len(ordered) - 1) // 2, len(ordered) - 1)][:limit]


def select_headline(bundle: EvidenceBundle) -> tuple[list[Result], SelectionDecision]:
    """Choose an interpretable reported scope and disclose the alternatives."""
    groups: dict[str, list[Result]] = {}
    for result in bundle.results:
        groups.setdefault(json.dumps(scope(result), sort_keys=True), []).append(result)
    if not groups:
        return [], SelectionDecision(rationale=["No structured result evidence is available."])
    # Exact metric mentions are only a tie-break cue. They cannot establish
    # support for a generated answer or repair a conflicted extracted row.
    finding_text = " ".join(c.text.casefold() for c in bundle.claims if c.field in ("results", "conclusion"))

    def rank(group):
        primary = [r for r in group if _primary(r, bundle.primary_model)]
        clean = [r for r in group if not r.warnings]
        usable_primary = [r for r in primary if not r.warnings and not _ablated(r)]
        values = {str(r.row.get("value", "")) for r in clean}
        external = any(not _primary(r, bundle.primary_model) for r in clean)
        metric = str(group[0].row.get("metric", "")).casefold()
        resource_metric = bool(re.search(r"\b(?:cost|time|duration|tokens?)\b", metric))
        return (
            not bool(usable_primary),
            not (len(values) > 1),
            not external,
            resource_metric,
            not bool(metric and metric in finding_text),
            not bool(clean),
            bool(re.search(r"reported.*text", group[0].table, re.I)),
            json.dumps(scope(group[0]), sort_keys=True),
        )

    chosen = min(groups.values(), key=rank)
    from results_settings import parse_quantities

    preferred_values = {
        float(q.number) for c in bundle.claims if c.field == "results" for q in parse_quantities(c.text)
    }
    selected = representative_rows(chosen, bundle.primary_model, preferred_values=preferred_values)
    chosen_scope = scope(chosen[0])
    decision = SelectionDecision(
        selected_row_ids=[r.id for r in selected],
        omitted_row_ids=sorted(r.id for r in bundle.results if r.id not in {x.id for x in selected}),
        selected_scope=chosen_scope,
        omitted_scopes=[json.loads(key) for key in sorted(groups) if json.loads(key) != chosen_scope],
        rationale=[
            "Prefer a clean primary-system row and a varying reported metric over identical ablation values.",
            "Prefer a varying outcome metric to resource-only metrics when both have a clean primary anchor. "
            "Exact metric/value mentions in saved results break ties but do not establish numeric support.",
            "Use external comparator value endpoints when available; otherwise sample recorded "
            "condition endpoints and median.",
            "Opaque identifiers and input ordering do not determine selected evidence meaning.",
            "Rows share the printed table, metric, dataset, group and first recorded condition clause. "
            "This reports a source scope, not a controlled comparison when remaining conditions differ or are missing.",
        ],
    )
    return selected, decision


def setup_match(text: str, bundle: EvidenceBundle, selected: list[Result]) -> int:
    """Require an explicit selected dataset/condition/metric in a setup sentence.

    No benchmark aliases or implied experimental identities are guessed. Missing
    context is preferable to a setup from another task. Exact table conditions
    remain available separately even when no prose setup can be bound.
    A -2 result marks an explicit other experiment and cannot use a shared-source fallback.
    """
    if not selected:
        return 0

    def contains(label, sentence):
        # Printed language directions use both English-to-French and English-French.
        # Normalize this connector only; do not infer benchmark aliases.
        label = re.sub(r"[-‐‑–—]to[-‐‑–—]", "-", label, flags=re.I)
        sentence = re.sub(r"[-‐‑–—]to[-‐‑–—]", "-", sentence, flags=re.I)
        parts = re.findall(r"[a-zA-Z]+|\d+", label)
        return bool(parts) and bool(re.search(r"\b" + r"[\W_]*".join(map(re.escape, parts)) + r"\b", sentence, re.I))

    selected_scope = scope(selected[0])
    dataset = selected_scope["dataset"]
    condition = selected_scope["condition_family"]
    matches_dataset = contains(dataset, text)
    matches_condition = contains(condition, text)
    other_conditions = {
        scope(result)["condition_family"]
        for result in bundle.results
        if str(result.row.get("dataset", "")) == dataset
        and str(result.row.get("metric", "")) == selected_scope["metric"]
    } - {condition, ""}
    if not matches_condition and any(contains(other, text) for other in other_conditions):
        return -2
    other_datasets = {str(r.row.get("dataset", "")) for r in bundle.results} - {dataset, ""}
    if not matches_dataset and any(contains(other, text) for other in other_datasets):
        return -2
    if dataset and not matches_dataset and not matches_condition:
        return -1
    if not dataset and not condition and not contains(selected_scope["metric"], text):
        return -1
    metric_setup = contains(selected_scope["metric"], text) and bool(
        re.search(r"\b(?:scale|evaluat\w*|train\w*|test|sample|raters?|participants?)\b", text, re.I)
    )
    return 30 * matches_dataset + 20 * matches_condition + 10 * metric_setup


def select_supporting(bundle: EvidenceBundle, headline: list[Result]) -> list[Result]:
    """Select a distinct, explicitly printed scope, preferring the same experiment.

    A paired measurement can explain an outcome/trade-off without asserting any
    derived relationship. Otherwise use the ordinary audited sampling policy.
    """
    if not headline:
        return []
    chosen = scope(headline[0])
    remaining = [r for r in bundle.results if scope(r) != chosen and not r.warnings]
    paired = [
        r
        for r in remaining
        if all(scope(r)[key] == chosen[key] for key in ("table", "dataset", "group", "condition_family"))
        and scope(r)["metric"] != chosen["metric"]
    ]
    candidates = paired or remaining
    if not candidates:
        return []
    rows, _ = select_headline(bundle.model_copy(update={"results": candidates}))
    return rows if rows and any(_primary(r, bundle.primary_model) for r in rows) else []
