"""
results_lookup.py — read reported scores back from Neo4j for the chat engine. No LLM.

`results_lookup(driver, model=..., metric=..., dataset=..., setting=...)` runs one parameterised
Cypher query over kg_v2's `SCORED_ON` edges and returns `results_core.ResultRow`s, grouped by
comparison (metric, dataset, setting), best first, with conflict flags set. The rows carry the
raw value text, its parsed number, the metric direction, the source table, pages and the
`source_chunks` that chat cites. `format_result_row` turns a row into one citable line.

Setting terms that are only quantities ("under 100 tokens", "Vision Tokens=100", "<= 400") are
matched by number and unit (results_settings), in Python, after a broad read; short model and
metric names ("T5", "F1") match exactly instead of as substrings.

Kept apart from results_core so that module stays free of Neo4j. The driver is injected, as in
every stage. Design notes: docs/design/results_table.md.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from results_core import ResultRow, disputed, flag_conflicts, group_rows, rank_rows, row_from_edge, table_values
from results_settings import Quantity, quantity_term, setting_matches

_log = logging.getLogger("results_lookup")

# The relationship type is a literal, not user input; kg_v2.RELATION_TYPES holds it too
# (kept out of the import so this module never pulls in kg_v2's heavy dependencies).
REL_TYPE = "SCORED_ON"
DEFAULT_LIMIT = 200
MIN_SUBSTRING_CHARS = 3  # normalised; a shorter model / metric name ("T5", "F1") must match exactly
# A setting without a digit holds no quantity: the broad read for quantity terms skips it.
# Fixed text, never user input.
HAS_DIGIT = "coalesce(r.setting, '') =~ '(?s).*[0-9].*'"

Terms = str | Sequence[str] | None


def normalise_term(text: str) -> str:
    """Case, spaces, hyphens and underscores dropped: "GPT-4o" and "gpt4o" meet, so do
    "top-1 acc" and "Top1 Acc". The Cypher below applies the same steps to the stored text."""
    return text.strip().lower().replace(" ", "").replace("-", "").replace("_", "")


def _terms(value: Terms) -> list[str]:
    """A filter as a de-duplicated list of normalised alternatives; empty means no filter."""
    items = [value] if isinstance(value, str) else list(value or [])
    out: list[str] = []
    for item in items:
        term = normalise_term(str(item))
        if term and term not in out:
            out.append(term)
    return out


def _norm(expr: str) -> str:
    """Cypher for `normalise_term` over an expression. `expr` is always one of the fixed
    property expressions below, never user text."""
    return f"replace(replace(replace(toLower({expr}), ' ', ''), '-', ''), '_', '')"


def _any_match(param: str, *exprs: str) -> str:
    tests = " OR ".join(f"{_norm(e)} CONTAINS q" for e in exprs)
    return f"any(q IN ${param} WHERE {tests})"


def _alias_match(param: str, node: str) -> str:
    return f"any(a IN coalesce({node}.aliases, []) WHERE any(q IN ${param} WHERE {_norm('a')} CONTAINS q))"


def _exact_match(param: str, node: str) -> str:
    """The entity's name or one of its aliases equals a term after normalisation."""
    return (
        f"{_norm(f'{node}.name')} IN ${param} OR any(a IN coalesce({node}.aliases, []) WHERE {_norm('a')} IN ${param})"
    )


def split_setting_terms(setting: Terms) -> tuple[list[str], list[list[Quantity]]]:
    """(substring terms, normalised; quantity terms, parsed). A term made only of quantities
    ("under 100 tokens", "Vision Tokens=100", "64") is matched by number and unit; any other
    term ("5-shot CoT", "Tiny (64 tokens)", "dev") keeps the substring test."""
    items = [setting] if isinstance(setting, str) else list(setting or [])
    substrings: list[str] = []
    quantities: list[list[Quantity]] = []
    for item in items:
        parsed = quantity_term(str(item))
        if parsed is not None:
            if parsed not in quantities:
                quantities.append(parsed)
        elif (term := normalise_term(str(item))) and term not in substrings:
            substrings.append(term)
    return substrings, quantities


def _name_filter(param: str, node: str, terms: list[str], params: dict, variants_exact: bool = False) -> str:
    """Model / metric test: substring for terms of MIN_SUBSTRING_CHARS or more, exact equality
    (`$<param>_exact`) for shorter ones, each against the name and the aliases. With
    `variants_exact`, a term inside another term of the same filter is exact too: "PaperTalker"
    next to "PaperTalker (w/o Par.)" then asks for those two rows, not every PaperTalker variant."""
    tests = []
    exact = [t for t in terms if len(t) < MIN_SUBSTRING_CHARS
             or (variants_exact and any(t != u and t in u for u in terms))]  # fmt: skip
    long = [t for t in terms if t not in exact]
    short = exact
    if long:
        params[param] = long
        tests += [_any_match(param, f"{node}.name"), _alias_match(param, node)]
    if short:
        params[f"{param}_exact"] = short
        tests.append(_exact_match(f"{param}_exact", node))
    return "(" + " OR ".join(tests) + ")"


def build_query(
    model: Terms = None,
    metric: Terms = None,
    dataset: Terms = None,
    setting: Terms = None,
    limit: int = DEFAULT_LIMIT,
    *,
    variants_exact: bool = False,
    table: Terms = None,
) -> tuple[str, dict]:
    """(Cypher, parameters). Every user value travels as a `$parameter`; the only text built
    into the query is fixed in this module. A filter matches by case-insensitive substring after
    `normalise_term`; a list matches any alternative. The model and metric filters also test the
    entity's aliases, and match a name shorter than MIN_SUBSTRING_CHARS exactly (and, with
    `variants_exact`, a name that another name of the same filter extends). A `table` filter
    ("Table 4") matches the edge's source table, or any table behind one of its values, exactly.

    Setting terms that are quantities are not tested here: the query reads every edge whose
    setting has a digit (or meets a substring term), and `results_lookup` filters by number."""
    where = ["r.value IS NOT NULL", "r.value <> ''"]
    params: dict = {}
    for param, node, terms in (("models", "m", _terms(model)), ("metrics", "met", _terms(metric))):
        if terms:
            where.append(_name_filter(param, node, terms, params, variants_exact))
    if datasets := _terms(dataset):
        params["datasets"] = datasets
        where.append("(" + _any_match("datasets", "coalesce(r.dataset, '')") + ")")
    if tables := _terms(table):
        params["tables"] = tables
        source = _norm("coalesce(r.table, '')")
        where.append(f"({source} IN $tables OR any(t IN coalesce(r.value_tables, []) WHERE {_norm('t')} IN $tables))")
    substrings, quantities = split_setting_terms(setting)
    setting_tests = [HAS_DIGIT] if quantities else []
    if substrings:
        params["settings"] = substrings
        setting_tests.append(_any_match("settings", "coalesce(r.setting, '')"))
    if setting_tests:
        where.append("(" + " OR ".join(setting_tests) + ")")
    params["limit"] = max(1, int(limit))
    cypher = f"""
        MATCH (m:Entity)-[r:{REL_TYPE}]->(met:Entity)
        WHERE {" AND ".join(where)}
        RETURN m.name AS model, met.name AS metric,
               coalesce(r.dataset, '') AS dataset, coalesce(r.setting, '') AS setting,
               r.value AS value, coalesce(r.values, []) AS values,
               coalesce(r.higher_is_better, 'unknown') AS hib,
               coalesce(r.table, '') AS `table`, coalesce(r.group, '') AS `group`,
               coalesce(r.pages, []) AS pages, coalesce(r.source_chunks, []) AS chunks,
               coalesce(r.value_tables, []) AS value_tables, coalesce(r.captions, []) AS captions,
               coalesce(r.unit, '') AS unit
        ORDER BY toLower(met.name), toLower(coalesce(r.dataset, '')),
                 toLower(coalesce(r.setting, '')), toLower(m.name)
        LIMIT $limit
    """
    return cypher, params


def _order(rows: list[ResultRow]) -> list[ResultRow]:
    """Comparisons in name order, each ranked best first with its first known direction."""
    ordered: list[ResultRow] = []
    groups = group_rows(rows)
    for key in sorted(groups, key=lambda k: tuple(part.lower() for part in k)):
        members = groups[key]
        known = next((r.higher_is_better for r in members if r.higher_is_better in ("yes", "no")), None)
        ordered.extend(rank_rows(members, known))
    return ordered


def results_lookup(
    driver,
    model: Terms = None,
    metric: Terms = None,
    dataset: Terms = None,
    setting: Terms = None,
    limit: int = DEFAULT_LIMIT,
    *,
    variants_exact: bool = False,
    table: Terms = None,
) -> list[ResultRow]:
    """Reported scores that match every given filter (all optional; none returns everything up
    to `limit`). Each filter is a string or a list of alternatives. Rows come grouped by
    (metric, dataset, setting) and best first within a group; `conflicts` is set on each.
    `best` is left False: whether a row wins depends on which rows are compared, so a caller
    that wants it calls `results_core.mark_best` on the rows it compares.

    A setting term made only of quantities ("under 100 tokens") matches by number and unit
    (results_settings): the query reads broadly and the rows are filtered here, so `limit` then
    caps the broad read.

    `limit` caps the edges read, taken in (metric, dataset, setting, model) order, so a capped
    answer can miss a group's best row; a warning is logged when the cap is hit."""
    cypher, params = build_query(model, metric, dataset, setting, limit, variants_exact=variants_exact, table=table)
    with driver.session() as s:
        records = s.run(cypher, **params).data()
    if len(records) >= params["limit"]:
        _log.warning("results_lookup hit its limit of %d edges; narrow the filters", params["limit"])
    rows = [row_from_edge(rec) for rec in records]
    substrings, quantities = split_setting_terms(setting)
    if quantities:
        read = len(rows)
        rows = [
            r
            for r in rows
            if any(t in normalise_term(r.setting) for t in substrings)
            or any(setting_matches(r.setting, q) for q in quantities)
        ]
        wanted = " or ".join(", ".join(q.describe() for q in qs) for qs in quantities)
        _log.info("results_lookup: settings with %s kept %d of %d edges", wanted, len(rows), read)
    flag_conflicts(rows)
    return _order(rows)


def format_result_row(row: ResultRow) -> str:
    """One citable line, always the same for the same row:
    "DeepSeek-V3 — MMLU on Fox (5-shot): 88.5 (higher is better; Table 3, p.12)".
    The note lists the direction when kg_v2 typed it, the source table (none for a score taken
    from a sentence), the pages, and any conflict flags; a row two tables report (table_values)
    gives each value with its table's caption instead of a conflict flag."""
    head = f"{row.model} — {row.metric}"
    if row.dataset:
        head += f" on {row.dataset}"
    if row.setting:
        head += f" ({row.setting})"
    pages = ", ".join(str(p) for p in row.pages) or (str(row.page) if row.page is not None else "")
    # The caption ("Table 4: Average bound values over 5 runs") tells two tables with the same
    # headers apart; the bare label when the edge has none. A row two tables report gets each
    # value beside its own table instead ("9.93 ± 1.67 [Table 4: Average bound …]").
    split = table_values(row)
    table = "" if split else " / ".join(row.captions) if row.captions else row.table
    source = ", ".join(
        part for part in (table, f"{'pp.' if len(row.pages) > 1 else 'p.'}{pages}" if pages else "") if part
    )
    notes = [
        {"higher": "higher is better", "lower": "lower is better"}.get(row.direction or "", ""),
        source,
        *(f"conflict: {c}" for c in disputed(row)),
    ]
    note = "; ".join(n for n in notes if n)

    def with_unit(v: str) -> str:
        return f"{v} {row.unit}" if row.unit and row.unit.casefold() not in v.casefold() else v

    def captioned(label: str) -> str:
        return next((c for c in row.captions if c == label or c.startswith(f"{label}:")), label)

    value = " | ".join(f"{with_unit(v)} [{captioned(t)}]" for t, v in split) if split else with_unit(row.value)
    return f"{head}: {value}" + (f" ({note})" if note else "")


VOCABULARY_PER_SLOT = 40  # names per slot shown to the chat's plan call


def result_vocabulary(driver, per_slot: int = VOCABULARY_PER_SLOT) -> dict[str, list[str]]:
    """The model, metric and dataset names the results tables print, most rows first: the chat's
    plan call sees them, so "the authors' deterministic classifier" is looked up as the table's
    "Ours - det" instead of a paraphrase no row contains. One read, no filter; at most `per_slot`
    names per slot (ties by name), and an empty slot is left out."""
    cypher = f"""
        MATCH (m:Entity)-[r:{REL_TYPE}]->(met:Entity)
        WHERE r.value IS NOT NULL AND r.value <> ''
        RETURN m.name AS model, met.name AS metric, coalesce(r.dataset, '') AS dataset, count(*) AS n
    """
    with driver.session() as s:
        records = s.run(cypher).data()
    counts: dict[str, dict[str, int]] = {"models": {}, "metrics": {}, "datasets": {}}
    for rec in records:
        for slot, key in (("models", "model"), ("metrics", "metric"), ("datasets", "dataset")):
            name = str(rec.get(key) or "").strip()
            if name:
                counts[slot][name] = counts[slot].get(name, 0) + int(rec.get("n") or 1)
    limit = max(1, int(per_slot))
    return {
        slot: [name for name, _ in sorted(names.items(), key=lambda kv: (-kv[1], kv[0].lower()))[:limit]]
        for slot, names in counts.items()
        if names
    }


_WORD = re.compile(r"[^\W_]+")
# Words a variant's name adds that say how, not what: "w/o" is "w", "o"; "(full)", "only".
_HOW_WORDS = frozenset({"w", "o", "wo", "with", "without", "no", "only", "and", "the", "of", "full", "base"})


def variant_words(name: str, known: Sequence[str]) -> list[str]:
    """The words a variant adds to the longest other name in `known` that it starts with:
    "PaperTalker (w/o Par.)" over "PaperTalker" → ["par"]. [] when it extends no known name,
    or adds only words like "w/o", "full", "only" and one-letter ones."""
    own = normalise_term(name)
    bases = [k for k in known if (kn := normalise_term(k)) and kn != own and own.startswith(kn)]
    if not bases:
        return []
    base_words = _WORD.findall(max(bases, key=lambda k: len(normalise_term(k))).lower())
    words = _WORD.findall(name.lower())
    for w in base_words:
        if w in words:
            words.remove(w)
    return [w for w in words if len(w) >= 2 and w not in _HOW_WORDS]


# An ablated variant: named by what it removes ("w/o Par.", "without MoE", "no cursor").
_ABLATION_MARK = re.compile(r"\bw/o\b|\bw\.o\.|\bwithout\b|\bno\s+[^\W\d_]|\bminus\b|\bremov", re.IGNORECASE)


def unasked_variants(names: Sequence[str], known: Sequence[str], question: str) -> list[str]:
    """The `names` that are ablated variants of another `known` name ("PaperTalker (w/o Par.)")
    although the question uses none of the words the variant adds. A planner shown the tables'
    names can pick such a variant for a question about another ablation ("the cursor ablation");
    the chat drops it. Only ablated variants: other variants ("Transformer (big)", "RAG-Sequence")
    are often meant by a description or a number the question gives, which words cannot check.
    A word counts as used when a question word starts with it ("par" in "parallel") or, from four
    letters on, it starts with the question word."""
    asked = _WORD.findall(question.lower())

    def used(word: str) -> bool:
        return any(q.startswith(word) or (len(q) >= 4 and word.startswith(q)) for q in asked)

    return [
        n
        for n in names
        if _ABLATION_MARK.search(n) and (added := variant_words(n, known)) and not any(used(w) for w in added)
    ]
