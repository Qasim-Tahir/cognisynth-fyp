"""Step 2.1 (2026-12-06): the fact inventory, the `plan/2` contract and `claims/1` are the defaults, and the
earlier modes stay selectable. `tests/unit/conftest.py` pins the earlier modes for the stage tests, so every
test here clears the variables first."""

import pytest

import fact_inventory as fi
import fact_plan as fp
import summarize_v2 as sv2
from tests.fixtures.fakes import FakeModels

VARIABLES = ("V2_FACT_INVENTORY", "V2_SUMMARY_CONTRACT", "V2_FACT_CLAIMS")


@pytest.fixture
def defaults(monkeypatch):
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)


def test_the_defaults_are_the_inventory_plan2_and_claims(defaults):
    assert fi.enabled() is True
    assert sv2.contract_version() == "plan/2"
    assert fp.claims_version() == fp.CLAIMS_VERSION and sv2.fact_claims_on()


@pytest.mark.parametrize(
    "name, value, check",
    [
        ("V2_FACT_INVENTORY", "off", lambda: fi.enabled() is False),
        ("V2_SUMMARY_CONTRACT", "plan/1", lambda: sv2.contract_version() == "plan/1"),
        ("V2_SUMMARY_CONTRACT", "legacy", lambda: sv2.contract_version() == "legacy" and not sv2.fact_claims_on()),
        ("V2_FACT_CLAIMS", "off", lambda: fp.claims_version() == "off"),
    ],
)
def test_the_earlier_modes_stay_selectable(defaults, monkeypatch, name, value, check):
    monkeypatch.setenv(name, value)
    assert check()


class _Chunk:
    def __init__(self, cid: str, figure_type: str, text: str = "Figure 1: a chart.") -> None:
        self.id, self.type, self.figure_type, self.text = cid, "picture", figure_type, text
        self.section_path, self.page_label = "5 Results", "p.6"


class _BM25:
    def scores(self, question: str) -> list[float]:
        return [3.0, 2.0, 1.0]


class _Corpus:
    def __init__(self, chunks) -> None:
        self.chunks, self.bm25 = chunks, _BM25()


def test_a_fact_source_chart_is_admitted_first_whatever_its_type():
    corpus = _Corpus([_Chunk("f1", "RESULT_CHART"), _Chunk("f2", "RESULT_CHART"), _Chunk("f3", "EXAMPLE_OUTPUT")])
    trace: list[dict] = []
    figs = sv2.retrieve_figures("results", "q", corpus, FakeModels(), k=2, trace=trace, required=["f3", "c9"])
    assert figs[0]["id"] == "f3" and len(figs) == 2
    assert {"id": "f3", "rerank_score": None, "bm25_score": None, "status": "fact_source"} in trace
    assert sum(t["status"] == "chosen" for t in trace) == 1  # the ranked pictures fill the one slot left
    assert sv2.retrieve_figures("abstract", "q", corpus, FakeModels(), required=["f1"])[0]["id"] == "f1"


def test_main_runs_end_to_end_on_the_defaults(defaults, monkeypatch, tmp_path):
    """The stage-3 `main` with the inventory, `plan/2` and `claims/1` all at their defaults: the inventory test
    of `main` (one extraction call, the field planned from it), with nothing pinned."""
    from tests.unit import test_summarize_v2_body_scope as body_scope

    body_scope.test_main_extracts_the_inventory_once_and_plans_the_field_from_it(monkeypatch, tmp_path)
    assert sv2.contract_version() == "plan/2" and sv2.fact_claims_on()
