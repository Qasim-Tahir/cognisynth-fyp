"""
results_core: number parsing, comparison grouping, ranking by metric direction, best-value
marking and the two conflict flags, on plain dicts (graph.json / Cypher spellings) and ResultRows.
"""

from __future__ import annotations

import json

import pytest

import results_core as rc
import results_table as rt


def row(model, value, metric="BLEU", dataset="WMT14", setting="EN-DE", hib="yes", **kw):
    return rc.ResultRow(model, metric, dataset, setting, value, hib, **kw)


# ── parsing ──────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("2.3 · 10^19", 2.3e19),
        ("1.4×10^{20}", 1.4e20),
        ("5 x 10^-3", 5e-3),
        ("3e-4", 3e-4),
        ("1.5E+3", 1500.0),
        ("2.3 · 10^−5", 2.3e-5),  # typographic minus in the exponent
        ("97.3% ± 0.1", 97.3),
        ("1,234.5", 1234.5),
        ("−1.5", -1.5),
        ("2 x 1024", 2.0),  # "x" is a power of ten only before "10^"
        ("640×640", 640.0),
        ("n/a", None),
        ("—", None),
        ("", None),
        (None, None),
        ("1e999", None),  # does not fit a float
        ("1.0 · 10^400", None),
        (True, None),
        (7, 7.0),
        (0.25, 0.25),
    ],
)
def test_parse_number(text, number):
    got = rc.parse_number(text)
    assert got == pytest.approx(number) if number is not None else got is None


def test_better_direction():
    assert [rc.better_direction(x) for x in ("yes", "no", "unknown", "", None, True, False)] == [
        "higher",
        "lower",
        None,
        None,
        None,
        "higher",
        "lower",
    ]


# ── grouping and field spellings ─────────────────────────────────────────────
def test_group_key_reads_rows_dicts_and_aliases():
    assert rc.group_key(row("A", "1")) == ("BLEU", "WMT14", "EN-DE")
    assert rc.group_key({"metric": "BLEU", "dataset": "WMT14", "setting": "EN-DE"}) == ("BLEU", "WMT14", "EN-DE")
    assert rc.group_key({"src": "A", "tgt": "BLEU", "dataset": None}) == ("BLEU", "", "")  # graph.json spelling


def test_group_rows_splits_comparisons_in_first_seen_order():
    rows = [row("A", "1"), row("B", "2", setting="EN-FR"), row("C", "3")]
    groups = rc.group_rows(rows)
    assert list(groups) == [("BLEU", "WMT14", "EN-DE"), ("BLEU", "WMT14", "EN-FR")]
    assert [r.model for r in groups[("BLEU", "WMT14", "EN-DE")]] == ["A", "C"]


# ── ranking ──────────────────────────────────────────────────────────────────
def test_rank_higher_is_better_descending():
    rows = [row("A", "23.75"), row("B", "28.4"), row("C", "27.3")]
    assert [r.model for r in rc.rank_rows(rows)] == ["B", "C", "A"]


def test_rank_lower_is_better_ascending():
    rows = [row("A", "0.05", hib="no"), row("B", "0.02", hib="no"), row("C", "0.10", hib="no")]
    assert [r.model for r in rc.rank_rows(rows)] == ["B", "A", "C"]


def test_rank_ranks_scientific_notation_by_magnitude_not_mantissa():
    rows = [row("GNMT", "1.4 · 10^20", hib="no"), row("Big", "2.3 · 10^19", hib="no")]
    assert [r.model for r in rc.rank_rows(rows)] == ["Big", "GNMT"]


def test_rank_puts_unparsable_last_and_ties_by_model_name():
    rows = [row("Z", "n/a"), row("b", "5"), row("A", "5"), row("C", "9")]
    assert [r.model for r in rc.rank_rows(rows)] == ["C", "A", "b", "Z"]


def test_rank_direction_override_and_dict_rows():
    rows = [{"model": "A", "value": "1", "hib": "unknown"}, {"model": "B", "value": "2", "hib": "unknown"}]
    assert [r["model"] for r in rc.rank_rows(rows)] == ["A", "B"]  # unknown ranks ascending
    assert [r["model"] for r in rc.rank_rows(rows, "yes")] == ["B", "A"]  # the comparison's direction wins


def test_sort_key_orders_by_comparison_then_rank():
    rows = [row("A", "1", metric="PPL", hib="no"), row("B", "9"), row("C", "10"), row("D", "2", metric="PPL", hib="no")]
    assert [r.model for r in sorted(rows, key=rc.sort_key)] == ["C", "B", "A", "D"]


# ── best ─────────────────────────────────────────────────────────────────────
def test_mark_best_follows_direction():
    hi = [row("A", "1"), row("B", "3")]
    lo = [row("A", "1", hib="no"), row("B", "3", hib="no")]
    assert [r.model for r in rc.mark_best(hi)] == ["B"]
    assert [r.model for r in rc.mark_best(lo)] == ["A"]
    assert [r.best for r in hi] == [False, True] and [r.best for r in lo] == [True, False]


def test_mark_best_marks_every_tie():
    rows = [row("A", "28.4"), row("B", "28.40"), row("C", "20")]
    assert [r.model for r in rc.mark_best(rows)] == ["A", "B"]


@pytest.mark.parametrize(
    "rows",
    [
        [row("A", "1")],  # one model is not a comparison
        [row("A", "1"), row("B", "n/a")],  # one parsable value
        [row("A", "1", hib="unknown"), row("B", "2", hib="unknown")],
        [row("A", "1", hib=""), row("B", "2", hib="")],
        [row("A", "1", hib="yes"), row("B", "2", hib="no")],  # mixed directions
        [row("A", "1"), row("B", "2", setting="EN-FR")],  # two comparisons of one row each
    ],
)
def test_mark_best_needs_a_real_comparison(rows):
    assert rc.mark_best(rows) == []
    assert not any(r.best for r in rows)


def test_mark_best_works_on_dict_rows_and_resets_stale_flags():
    rows = [
        {"src": "A", "tgt": "m", "value": "1", "higher_is_better": "yes", "best": True},
        {"src": "B", "tgt": "m", "value": "2", "higher_is_better": "yes"},
    ]
    rc.mark_best(rows)
    assert [r["best"] for r in rows] == [False, True]


# ── conflicts: one edge, several numbers ─────────────────────────────────────
def test_value_conflict_flags_distinct_numbers_in_one_edge():
    r = row("A", "28.4", values=["28.4", "27.9"])
    assert rc.value_conflict(r) == "multiple_values: 28.4 | 27.9"
    flagged = rc.flag_conflicts([r])
    assert flagged == [r] and r.conflicts == ["multiple_values: 28.4 | 27.9"]


def test_value_conflict_ignores_formatting_and_unparsable_texts():
    assert rc.value_conflict(row("A", "28.4", values=["28.40", "28.4%", "28.4 ± 0.1"])) is None
    assert rc.value_conflict(row("A", "28.4", values=["n/a", "—"])) is None
    assert rc.value_conflict(row("A", "n/a", values=["see text"])) is None
    assert rc.value_conflict(row("A", "1.0 · 10^3", values=["1000"])) is None


def test_value_conflict_names_the_table_of_each_value_when_they_differ():
    # pacbayes Tables 4 (bounds) and 5 (test values) share their headers, so one edge holds both
    edge = {
        "model": "Ours - det",
        "metric": "DP",
        "dataset": "GERMAN",
        "setting": "DP; GENDER",
        "value": "9.93 ± 1.67",
        "values": ["9.93 ± 1.67", "2.89 ± 1.61"],
        "value_tables": ["Table 4", "Table 5"],
        "captions": ["Table 4: Average bound values", "Table 5: Average test values"],
        "unit": "",
    }
    r = rc.row_from_edge(edge)
    assert r.value_tables == {"9.93 ± 1.67": "Table 4", "2.89 ± 1.61": "Table 5"}
    assert r.captions == ["Table 4: Average bound values", "Table 5: Average test values"]
    assert rc.value_conflict(r) == "multiple_values: 9.93 ± 1.67 [Table 4] | 2.89 ± 1.61 [Table 5]"
    # one table (or none known): the old untagged text
    same = {**edge, "value_tables": ["Table 4", "Table 4"]}
    assert rc.value_conflict(rc.row_from_edge(same)) == "multiple_values: 9.93 ± 1.67 | 2.89 ± 1.61"
    mixed = {**edge, "value_tables": ["Table 4", ""]}
    assert rc.value_conflict(rc.row_from_edge(mixed)).endswith(f"2.89 ± 1.61 [{rc.TEXT_GROUP}]")
    # a list that does not line up with the values is ignored
    assert rc.row_from_edge({**edge, "value_tables": ["Table 4"]}).value_tables == {}


def _split_row(values, tables):
    r = rc.ResultRow("Ours - det", "DP", "GERMAN", "DP; GENDER", values[0], "no")
    r.values, r.value_tables = list(values), dict(zip(values, tables, strict=True))
    rc.flag_conflicts([r])
    return r


def test_table_values_pairs_each_value_with_its_own_table_and_is_not_a_dispute():
    r = _split_row(["9.93 ± 1.67", "2.89 ± 1.61"], ["Table 4", "Table 5"])
    assert rc.table_values(r) == [("Table 4", "9.93 ± 1.67"), ("Table 5", "2.89 ± 1.61")]
    assert r.conflicts and rc.disputed(r) == []  # the flag stays for results tables; chat reads it as two tables


@pytest.mark.parametrize(
    "values, tables",
    [
        (["19.15", "39.8", "3.93"], ["Table 4", "Table 4", "Table 5"]),  # Table 4 printed two of them
        (["88.5", "88.1"], ["Table 3", ""]),  # one came from a sentence
        (["88.5", "88.5"], ["Table 3", "Table 4"]),  # one number: nothing to split
    ],
)
def test_table_values_is_empty_when_a_table_or_the_text_disputes_the_row(values, tables):
    r = _split_row(values, tables)
    assert rc.table_values(r) == []
    assert rc.disputed(r) == r.conflicts


def test_value_conflict_reads_value_plus_values_on_dicts():
    flags = rc.value_conflict({"value": "1", "values": ["2"]})
    assert flags == "multiple_values: 1 | 2"
    assert rc.value_conflict({"value": "1", "values": "2"}) == "multiple_values: 1 | 2"  # a bare string
    assert rc.value_conflict({"value": "1"}) is None


# ── conflicts: one result, several tables ────────────────────────────────────
def test_table_conflict_flags_every_row_of_a_result_reported_by_two_tables():
    a, b = row("Big", "28.4", table="Table 2"), row("Big", "28.1", table="Table 4")
    other = row("Base", "27.3", table="Table 2")
    flagged = rc.flag_conflicts([a, b, other])
    assert flagged == [a, b]
    assert a.conflicts == b.conflicts == ["multiple_tables: Table 2 (28.4) | Table 4 (28.1)"]
    assert other.conflicts == []


def test_table_conflict_counts_a_sentence_as_a_source_and_is_case_insensitive():
    a = row("Big", "28.4", table="Table 2")
    b = row("big ", "28.4", table="", dataset="wmt14")  # same result, from the text, same value
    rc.flag_conflicts([a, b])
    assert a.conflicts == b.conflicts == [f"multiple_tables: Table 2 (28.4) | {rc.TEXT_GROUP} (28.4)"]


def test_same_table_or_different_setting_is_not_a_table_conflict():
    rows = [row("A", "1", table="Table 2"), row("A", "2", table="Table 2"), row("A", "3", setting="x", table="Table 3")]
    assert rc.flag_conflicts(rows) == []


def test_both_conflicts_can_sit_on_one_row_and_flags_are_recomputed():
    a, b = row("A", "1", table="T1", values=["1", "2"]), row("A", "3", table="T2")
    rc.flag_conflicts([a, b])
    assert [c.split(":")[0] for c in a.conflicts] == ["multiple_values", "multiple_tables"]
    assert [c.split(":")[0] for c in b.conflicts] == ["multiple_tables"]
    rc.flag_conflicts([a])  # alone, the table conflict is gone
    assert [c.split(":")[0] for c in a.conflicts] == ["multiple_values"]


def test_flag_conflicts_never_drops_rows_and_sets_dict_keys():
    rows = [
        {"model": "A", "metric": "m", "value": "1", "table": "T1"},
        {"model": "A", "metric": "m", "value": "2", "table": "T2"},
        {"model": "B", "metric": "m", "value": "5"},
    ]
    flagged = rc.flag_conflicts(rows)
    assert len(rows) == 3 and flagged == rows[:2]
    assert rows[2]["conflicts"] == [] and rows[0]["conflicts"] == ["multiple_tables: T1 (1) | T2 (2)"]


# ── rows from edges ──────────────────────────────────────────────────────────
def test_row_from_edge_reads_graph_json_and_cypher_spellings():
    graph = {
        "src": "A",
        "tgt": "BLEU",
        "value": " 28.4 ",
        "values": ["28.4", "27.9"],
        "dataset": "WMT14",
        "setting": "EN-DE",
        "higher_is_better": "yes",
        "table": "Table 2",
        "group": "g",
        "pages": [8, 9],
        "source_chunks": ["chunk_00035", "chunk_00036"],
    }
    cypher = {
        "model": "A",
        "metric": "BLEU",
        "value": "28.4",
        "dataset": "WMT14",
        "setting": "EN-DE",
        "hib": "yes",
        "pages": [8],
        "chunks": ["chunk_00035"],
    }
    r = rc.row_from_edge(graph)
    assert (r.model, r.metric, r.value, r.higher_is_better, r.table, r.group) == (
        "A",
        "BLEU",
        "28.4",
        "yes",
        "Table 2",
        "g",
    )
    assert (r.page, r.chunk, r.values) == (8, "chunk_00035", ["28.4", "27.9"])
    c = rc.row_from_edge(cypher)
    assert (c.model, c.metric, c.higher_is_better, c.page, c.chunk, c.table, c.values) == (
        "A",
        "BLEU",
        "yes",
        8,
        "chunk_00035",
        "",
        ["28.4"],
    )


def test_row_from_edge_defaults_for_missing_and_null_fields():
    r = rc.row_from_edge({"model": "A", "metric": "m", "value": 5, "dataset": None, "hib": None, "pages": None})
    assert (r.value, r.dataset, r.higher_is_better, r.page, r.chunk) == ("5", "", "unknown", None, "")


# ── through results_table ────────────────────────────────────────────────────
def _so(model, value, table, **kw):
    return {
        "src": model,
        "type": "SCORED_ON",
        "tgt": "BLEU",
        "value": value,
        "dataset": "WMT14",
        "setting": "EN-DE",
        "higher_is_better": "yes",
        "table": table,
        "pages": [8],
        "source_chunks": ["chunk_00035"],
        **kw,
    }


def test_build_tables_exposes_conflicts_without_dropping_rows_or_changing_exports():
    graph = {
        "relations": [
            _so("Big", "28.4", "Table 2", values=["28.4", "29.0"]),
            _so("Base", "27.3", "Table 2"),
            _so("Base", "27.1", "Table 4"),
            _so("Base", "20", "Table 5"),
            _so("Base", "21", "Table 5"),  # replaces the line above, like Neo4j's MERGE
        ]
    }
    tables = rt.build_tables(graph)
    rows = {(t.name, r.model): r for t in tables for r in t.rows}
    assert len(rows) == 4
    assert rows[("Table 2", "Big")].conflicts == ["multiple_values: 28.4 | 29.0"]
    assert rows[("Table 2", "Base")].conflicts == [
        "multiple_tables: Table 2 (27.3) | Table 4 (27.1) | Table 5 (21 / 20)"
    ]
    assert rows[("Table 5", "Base")].values == ["20", "21"] and rows[("Table 5", "Base")].value == "21"

    # the conflict fields stay out of every export (they are API-only)
    exported = json.loads(rt.to_json(tables))
    keys = {k for t in exported["tables"] for r in t["rows"] for k in r}
    assert keys == {
        "model",
        "metric",
        "dataset",
        "setting",
        "value",
        "higher_is_better",
        "group",
        "page",
        "chunk",
        "best",
    }
    assert "conflict" not in rt.to_csv(tables) + rt.to_markdown(tables) + rt.to_latex(tables)


def test_results_table_keeps_its_old_names():
    assert rt.ResultRow is rc.ResultRow and rt.TEXT_GROUP == rc.TEXT_GROUP
    assert rt._number("3e-4") == rc.parse_number("3e-4")
    assert rt._rank_key(row("A", "1")) == rc.rank_key(row("A", "1"))
    rows = [row("A", "1"), row("B", "2")]
    rt._mark_best(rows)
    assert [r.best for r in rows] == [False, True]


def test_row_keeps_every_page_and_chunk_and_exposes_number_and_direction():
    edge = {"model": "A", "metric": "m", "value": "2.3 · 10^19", "hib": "no", "pages": [8, 9], "chunks": ["c1", "c2"]}
    r = rc.row_from_edge(edge)
    assert (r.pages, r.source_chunks, r.page, r.chunk) == ([8, 9], ["c1", "c2"], 8, "c1")
    assert (r.number, r.direction) == (2.3e19, "lower")
    assert rc.row_from_edge({"model": "A", "metric": "m", "value": "n/a"}).number is None
    assert rc.row_from_edge({"model": "A", "metric": "m", "value": "1"}).direction is None
