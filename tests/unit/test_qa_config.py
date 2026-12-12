"""Validated source controls shared by worker, CLI and evaluation."""

import pytest


def test_config_defaults_and_unknown_settings():
    from qa_config import QAConfig

    assert all(QAConfig.from_env({}).as_dict().values())
    with pytest.raises(ValueError):
        QAConfig.from_env({"QA_HYDE": "maybe"})
    with pytest.raises(ValueError):
        QAConfig.from_mapping({"unknown": False})


def test_disabled_sources_are_absent_from_generation_and_verification(monkeypatch):
    from qa_config import QAConfig
    from summarize_v2 import GraphFact
    from tests.unit.test_qa_engine_v2 import engine, hit
    from tests.unit.test_qa_evidence_contract import supportive_llm

    llm = supportive_llm("FooNet scores 88 on Fox [C1].")
    eng = engine(
        llm,
        hits={"all": [hit("figure", "FIGURE SECRET", 1, ctype="figure"), hit("text", "FooNet scores 88 on Fox.", 0.9)]},
        triples=[GraphFact("GRAPH SECRET", ["g"])],
    )
    eng.get_graph_neighborhood = lambda entities: pytest.fail("disabled graph read")
    monkeypatch.setattr("qa_engine_v2.SUMMARY_PATH", None)
    out = eng.answer_question(
        "score?",
        return_full=True,
        config=QAConfig(
            hyde=False, graph_facts=False, results_routing=False, figure_chunks=False, summary_prefix=False
        ),
    )
    assert not out["retrieval_meta"]["hyde_used"]
    assert "SECRET" not in out["context"]
    assert all("SECRET" not in p for p in llm.prompts("Verdicts"))
    assert out["retrieval_meta"]["config"]["figure_chunks"] is False
