"""Primary evidence and retained-call completion regressions, entirely offline."""

import pytest

import qa_engine_v2 as qa
from llm_client import LLMResult
from summarize_v2 import GraphFact
from tests.fixtures.fakes import StubLLM
from tests.unit.test_qa_engine_v2 import PLAN, engine, hit


def supportive_llm(answer):
    return StubLLM(
        {
            "QueryPlan": PLAN,
            "text": answer,
            "Verdicts": qa.Verdicts(verdicts=[qa.ClaimVerdict(id=0, verdict="SUPPORTED", reason="scripted")]),
        }
    )


@pytest.mark.parametrize("sources", [{}, {"primary": "FooNet actually scores 88."}])
def test_graph_verification_never_uses_the_derived_claim_as_source(monkeypatch, sources):
    monkeypatch.setenv("QA_ROUTING", "0")
    llm = supportive_llm("FooNet scores 99 on Fox [G1].")
    eng = engine(llm, triples=[GraphFact("FooNet scores 99 on Fox.", ["primary"])])
    eng.chunk_texts = lambda ids: sources
    out = eng.answer_question("score?", return_full=True)
    prompts = llm.prompts("Verdicts")
    assert all("Knowledge graph fact:" not in p for p in prompts)
    if not sources:
        assert out["verified"] is None and out["checks"]["unchecked"] == 1
        assert not prompts
    else:
        assert out["verified"] is False
        assert not prompts


def test_blank_primary_evidence_is_unchecked_without_judge_call():
    llm = supportive_llm("")
    out = engine(llm).verify_faithfulness("FooNet scores 99 on Fox [G1].", {"G1": ""})
    assert out["verified"] is None and not llm.prompts("Verdicts")


@pytest.mark.parametrize(
    ("reason", "retry", "complete"), [("length", False, False), ("stop", True, True), ("", False, None)]
)
def test_completion_tracks_retained_generation(monkeypatch, reason, retry, complete):
    monkeypatch.setenv("QA_ROUTING", "0")
    llm = supportive_llm("FooNet scores 88 on Fox [C1].")
    generate = llm.generate

    def reply(*a, **kw):
        result = generate(*a, **kw)
        if kw.get("schema") is None:
            return LLMResult(result.text, "fake", finish_reason=reason, length_retry=retry)
        return result

    llm.generate = reply
    out = engine(llm, hits={"all": [hit("primary", "FooNet scores 88 on Fox.", 0.9)]}).answer_question(
        "score?", return_full=True
    )
    assert out["completion"]["complete"] is complete
    assert out["completion"]["retried"] is retry
    assert out["completion"]["producer"] == "generation"
    assert out["verified"] is True


def test_computed_fact_rejects_tampered_delta():
    from qa_routes import ablation_fact, validate_computed_fact
    from tests.unit.test_qa_routes import row

    fact = ablation_fact(row("FooNet", "88.5"), row("FooNet w/o MoE", "85.2"))
    assert validate_computed_fact(fact)
    fact.data["absolute"] = 99
    assert not validate_computed_fact(fact)


def test_general_graph_discloses_all_conflicting_values_and_legacy_value():
    row = {
        "src": "FooNet",
        "rel": "SCORED_ON",
        "tgt": "accuracy",
        "value": "88.5",
        "values": ["88.5", "88.1"],
        "chunks": ["table", "figure"],
        "dataset": "MMLU",
    }
    line = qa.QAEngine._format_edge(row)
    assert "88.5" in line and "88.1" in line and "conflicting observations" in line
    assert "table" in line and "figure" in line
    row.pop("values")
    assert "conflicting observations" not in qa.QAEngine._format_edge(row)


@pytest.mark.parametrize("finish", ["stop", "length"])
def test_row_repair_completion_follows_retained_replacement(monkeypatch, finish):
    monkeypatch.setenv("QA_ROUTING", "0")
    monkeypatch.setattr(qa, "number_provenance", lambda *a: [{"definite": [{"correct": "use correct row"}]}])
    llm = supportive_llm("unused")
    llm.replies["text"] = [
        LLMResult("FooNet scores 99 [C1].", "initial", finish_reason="length"),
        LLMResult("FooNet scores 88 [C1].", "repair", finish_reason=finish),
    ]
    out = engine(llm, hits={"all": [hit("source", "FooNet scores 88.", 1, ctype="table")]}).answer_question(
        "score?", return_full=True
    )
    assert out["completion"]["producer"] == "row_repair"
    assert out["completion"]["model"] == "repair"
    assert out["completion"]["complete"] is (finish == "stop")


def test_failed_row_repair_preserves_initial_completion(monkeypatch):
    from llm_client import LLMUnavailable

    monkeypatch.setenv("QA_ROUTING", "0")
    monkeypatch.setattr(qa, "number_provenance", lambda *a: [{"definite": [{"correct": "correct"}]}])
    llm = supportive_llm("unused")
    llm.replies["text"] = [
        LLMResult("FooNet scores 88 [C1].", "initial", finish_reason="length", length_retry=True),
        LLMUnavailable("quota"),
    ]
    out = engine(llm, hits={"all": [hit("source", "FooNet scores 88.", 1, ctype="table")]}).answer_question(
        "q", return_full=True
    )
    assert out["completion"]["producer"] == "generation"
    assert out["completion"]["retried"] and out["completion"]["truncated"]


def test_source_read_failure_keeps_graph_claim_unchecked(monkeypatch):
    from tests.fixtures.fakes import neo4j_mock

    monkeypatch.setenv("QA_ROUTING", "0")
    driver, session = neo4j_mock()
    session.run.side_effect = RuntimeError("offline")
    eng = engine(
        supportive_llm("FooNet scores 99 on Fox [G1]."), triples=[GraphFact("score99", ["missing"])], driver=driver
    )
    out = eng.answer_question("q", return_full=True)
    assert out["verified"] is None and out["checks"]["unchecked"] == 1


@pytest.mark.parametrize("quantity", ["1e-4", "2.3 × 10^19"])
def test_primary_numeric_guard_preserves_scientific_quantities(quantity):
    from doc_utils import parse_result_quantity

    assert parse_result_quantity(quantity).mean in qa.numeric_values("Reported compute: " + quantity + " FLOPs")


def test_primary_guard_distinguishes_adjacent_large_values():
    assert qa.numeric_values("1000000000000000000001 FLOPs") != qa.numeric_values("1000000000000000000000 FLOPs")


def test_computed_numeric_allowance_excludes_digits_in_identifiers():
    from qa_routes import ablation_fact
    from tests.unit.test_qa_routes import row

    fact = ablation_fact(row("FooNet-7B", "88.5"), row("FooNet-7B w/o MoE", "85.2"))
    assert 7 not in qa.computed_values(fact)


def test_large_float_collapsed_ablation_is_not_validated():
    from qa_routes import ablation_fact, validate_computed_fact
    from tests.unit.test_qa_routes import row

    fact = ablation_fact(row("FooNet", "1000000000000000000000"), row("FooNet w/o MoE", "1000000000000000000001"))
    assert not validate_computed_fact(fact)


def test_comparison_with_float_collapsed_ranking_is_not_validated():
    from qa_routes import comparison_fact, validate_computed_fact
    from tests.unit.test_qa_routes import row

    rows = [row("FooNet", "1000000000000000000000"), row("BarNet", "1000000000000000000001")]
    fact = comparison_fact(("accuracy", "MMLU", "5-shot"), rows)
    assert not validate_computed_fact(fact)
