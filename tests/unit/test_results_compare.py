from dataclasses import replace

import pytest

from qa_routes import comparison_fact
from results_compare import compare_rows, inspect_rows
from results_core import ResultRow
from results_table import build_tables, to_csv, to_json, to_latex, to_markdown

A = ResultRow("Full", "Accuracy", "Bench", "data=test", "80%", "yes", source_chunks=["chunk_00001"])
B = replace(A, model="Reduced", value="60%", source_chunks=["chunk_00002"])


def test_percentage_points_and_relative_percentage_are_distinct():
    got = compare_rows([A, B], 0, 1)
    assert got["compatible"]
    assert (got["absolute"], got["absolute_unit"], got["relative"]) == (-20, "percentage points", -25)
    assert got["ranking"]["best"] == ["Full"]
    assert got["rows"][1]["source_chunks"] == ["chunk_00002"]


@pytest.mark.parametrize(
    "over",
    [
        {"metric": "Loss"},
        {"dataset": "Other"},
        {"setting": "data=train"},
        {"value": "0.6"},
        {"value": "60 | 61"},
        {"value": "60 ± 1"},
        {"value": "n/a"},
        {"value": "1e999"},
        {"conflicts": ["multiple_values: 60 | 61"]},
    ],
)
def test_incompatible_or_ambiguous_values_are_explained(over):
    result = compare_rows([A, replace(B, **over)], 0, 1)
    assert not result["compatible"] and result["reason"]


def test_unknown_and_mixed_directions_never_assign_a_winner():
    for direction in ["unknown", "no"]:
        got = compare_rows([A, replace(B, higher_is_better=direction)], 0, 1)
        assert got["compatible"] and not got["ranking"]["ranked"] and got["ranking"]["best"] == []
        assert got["effect"] is None


def test_ablation_requires_one_explicit_changed_condition():
    assert compare_rows([A, B], 0, 1, "ablation", "model")["compatible"]
    other = replace(A, setting="data=train", value="60%")
    assert compare_rows([A, other], 0, 1, "ablation", "setting")["compatible"]
    assert not compare_rows([A, other], 0, 1, "ablation", "model")["compatible"]
    assert not compare_rows([A, replace(B, setting="data=train")], 0, 1, "ablation", "model")["compatible"]
    assert not compare_rows(
        [replace(A, setting="x=1;y=2"), replace(A, setting="x=3;y=4")], 0, 1, "ablation", "setting"
    )["compatible"]


def test_zero_reference_keeps_absolute_but_relative_is_undefined():
    got = compare_rows([replace(A, value="0%"), B], 0, 1)
    assert got["compatible"] and got["relative"] is None and got["absolute"] == 60


def test_row_ids_and_missing_values_are_bounded():
    assert not compare_rows([A, B], 0, 0)["compatible"]
    assert not compare_rows([A, B], -1, 1)["compatible"]
    assert not compare_rows([A, B], 0, 2)["compatible"]
    assert inspect_rows([A])[0]["id"] == 0
    assert inspect_rows([replace(A, value="1e999")])[0]["number"] is None


def test_chat_card_warns_about_confounded_comparisons_without_changing_the_evidence_text():
    fact = comparison_fact(("Accuracy", "Bench", ""), [A, replace(B, setting="data=train")])
    got = fact.as_dict()
    assert got["text"] == fact.text and "settings differ" in got["display_warning"]
    assert len(got["rows"]) == 2


def test_inspection_keeps_all_existing_export_formats_identical():
    graph = {
        "relations": [
            {"type": "SCORED_ON", "src": "Full", "tgt": "Accuracy", "value": "80%", "higher_is_better": "yes"}
        ]
    }
    tables = build_tables(graph)
    renderers = [to_csv, to_json, to_markdown, to_latex]
    before = [f(tables) for f in renderers]
    inspect_rows([r for t in tables for r in t.rows])
    assert [f(tables) for f in renderers] == before
