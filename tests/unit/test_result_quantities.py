"""Scientific quantities require an explicitly typed metric column."""

import pytest

import doc_utils as du
import kg_v2 as kg
import results_core as rc
from tests.unit.test_kg_v2_ontology import BLANK, _schema, _view


@pytest.mark.parametrize(
    "raw,number,spread,unit",
    [
        ("1e-4", 1e-4, None, ""),
        ("−1.5E+3 FLOPs", -1500, None, "flops"),
        ("2.3 × 10^19", 2.3e19, None, ""),
        ("1.4·10^{20}", 1.4e20, None, ""),
        ("97.3%", 97.3, None, "%"),
        ("21.45 ± 0.07", 21.45, 0.07, ""),
        ("1e-4 ± 2e-6 s", 1e-4, 2e-6, "s"),
    ],
)
def test_full_quantity_representation(raw, number, spread, unit):
    q = du.parse_result_quantity(raw)
    assert q.raw == raw
    assert float(q.mean) == pytest.approx(number)
    assert (float(q.spread) if q.spread is not None else None) == spread
    assert q.unit == unit
    assert rc.parse_number(raw) == pytest.approx(number)


@pytest.mark.parametrize("raw", ["0.609 0.116", "2.3 × 1019", "1e-4 2e-4"])
def test_merged_or_flattened_quantities_are_rejected(raw):
    assert du.parse_result_quantity(raw) is None
    assert not du.is_numeric_cell(raw, allow_scientific=True)


def test_compute_result_column_admits_scientific_but_learning_rate_does_not():
    view = _view([["FooNet", "2.3 × 10^19", "1e-4"]], paths=[["Model"], ["FLOPs"], ["Learning rate"]])
    columns = [
        dict(index=0, role="label", **BLANK),
        dict(index=1, role="metric", **BLANK),
        dict(index=2, role="other", **BLANK),
    ]
    columns[1]["metric"] = "FLOPs"
    rels = kg.table_relations(_schema(cols=columns), view, [])
    assert [(r["target"], r["value"]) for r in rels] == [("FLOPs", "2.3 × 10^19")]
    assert not du.is_numeric_cell("1e-4")


def test_flattened_exponent_is_flagged_for_evidence_recovery():
    view = _view([["FooNet", "2.3 × 1019"]])
    assert "ambiguous_exponent" in du.table_quality_flags(view, [], 0)


@pytest.mark.parametrize(
    "source,expected",
    [
        ("scores 99 on Fox.", [(99, "")]),
        ("cost is 2.3e19 FLOPs on Fox.", [(2.3e19, "flops")]),
        ("precision is 97.3 percent on Fox.", [(97.3, "%")]),
        ("FooNet99 achieves 7.3.", [(7.3, "")]),
        ("invalid 1e- and 2.3 × 10^{20", []),
    ],
)
def test_source_quantity_boundaries_allow_prose_after_whitespace(source, expected):
    found = [(float(q.mean), q.unit) for q in du.result_quantities_in_text(source)]
    assert found == expected
