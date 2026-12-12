import pytest

import qa_engine_v2 as qa
from llm_client import LLMUnavailable
from qa_repair import MAX_REPAIR_CLAIMS, REFUSAL, SentenceRepair, SentenceRepairs, repair_answer
from results_core import ResultRow
from tests.fixtures.fakes import StubLLM
from tests.unit.test_qa_engine_v2 import PLAN, engine, hit

GOOD = "The encoder uses local attention [C1]."
BAD = "The decoder uses global attention [C1]."


def verification(answer, bad=(), unchecked=()):
    claims = qa.answer_claims(answer)
    flags = [{"claim": c, "chunk_id": ",".join(labs), "reason": "wrong"} for c, labs in claims if c in bad]
    un = [
        {"claim": c, "reason": "no citation" if not labs else "over the verification limit"}
        for c, labs in claims
        if c in unchecked
    ]
    return {
        "verified": False if flags else None if un else True,
        "flags": flags,
        "unchecked": un,
        "checks": {
            "claims": len(claims),
            "supported": len(claims) - len(flags) - len(un),
            "flagged": len(flags),
            "unchecked": len(un),
        },
    }


def run_repair(answer, initial, llm, search=None, verify=None):
    return repair_answer(
        answer,
        initial,
        llm,
        claims_fn=qa.answer_claims,
        normalize=qa.normalise_citations,
        cite_pattern=qa._CITE_GROUP,
        search=search or (lambda c: ({"C2": "correct evidence"}, "vector")),
        verify=verify or (lambda text, ev: verification(text)),
        evidence={"C1": "old evidence"},
    )


def test_supported_answer_is_unchanged_and_costs_nothing():
    llm = StubLLM({})
    out, verdict, audit = run_repair(GOOD, verification(GOOD), llm)
    assert out == GOOD and verdict["verified"] and not audit["attempted"] and llm.calls == []


def test_repairs_only_flagged_sentence_preserving_supported_markdown_and_citations():
    answer = "## Method\n\n- " + GOOD + "\n- " + BAD
    bad = qa.answer_claims(BAD)[0][0]
    llm = StubLLM(
        {
            "SentenceRepairs": SentenceRepairs(
                sentences=[SentenceRepair(id=1, text="The decoder uses sparse attention [C2].")]
            )
        }
    )
    out, verdict, audit = run_repair(answer, verification(answer, [bad]), llm)
    assert "## Method\n\n- " + GOOD in out
    assert "global attention" not in out and "sparse attention" in out
    assert verdict["verified"] and verdict["checks"]["supported"] == 2
    assert audit["rewrite_calls"] == audit["recheck_calls"] == 1 and len(llm.calls) == 1


@pytest.mark.parametrize(
    "reply",
    [
        LLMUnavailable("quota"),
        SentenceRepairs(sentences=[]),
        SentenceRepairs(sentences=[SentenceRepair(id=0, text="The decoder still invents things [C99].")]),
        SentenceRepairs(sentences=[SentenceRepair(id=0, text=BAD), SentenceRepair(id=0, text=BAD)]),
    ],
)
def test_failed_missing_duplicate_or_unknown_citation_repairs_are_dropped(reply):
    bad = qa.answer_claims(BAD)[0][0]
    out, verdict, audit = run_repair(BAD, verification(BAD, [bad]), StubLLM({"SentenceRepairs": reply}))
    assert out == REFUSAL and verdict["checks"]["claims"] == 0 and audit["dropped"] == [bad]


def test_uncited_claim_is_retrieved_and_rejected_when_recheck_fails():
    answer = "The decoder uses global attention."
    claim = qa.answer_claims(answer)[0][0]
    searches = []
    llm = StubLLM({"SentenceRepairs": SentenceRepairs(sentences=[SentenceRepair(id=0, text=BAD)])})

    def search(c):
        searches.append(c)
        return {"C1": "new evidence"}, "vector"

    out, _, audit = run_repair(
        answer,
        verification(answer, unchecked=[claim]),
        llm,
        search,
        lambda text, ev: verification(text, [qa.answer_claims(text)[0][0]]),
    )
    assert out == REFUSAL and searches == [claim] and audit["recheck_calls"] == 1


def test_bound_drops_excess_targets_without_more_calls():
    answer = "\n".join(f"The component {i} uses local attention." for i in range(MAX_REPAIR_CLAIMS + 3))
    claims = [c for c, _ in qa.answer_claims(answer)]
    searches = []
    out, _, audit = run_repair(
        answer,
        verification(answer, unchecked=claims),
        StubLLM({"SentenceRepairs": SentenceRepairs(sentences=[])}),
        lambda c: (searches.append(c) or {"C1": "evidence"}, "vector"),
    )
    assert out == REFUSAL and len(searches) == MAX_REPAIR_CLAIMS and len(audit["dropped"]) == len(claims)


def test_cited_claims_over_existing_cap_stay_explicitly_unchecked():
    answer = GOOD + "\n" + BAD + "\nAnother component uses global attention [C1]."
    _good, bad, extra = [c for c, _ in qa.answer_claims(answer)]
    out, verdict, _ = run_repair(
        answer, verification(answer, [bad], [extra]), StubLLM({"SentenceRepairs": SentenceRepairs(sentences=[])})
    )
    assert GOOD in out and verdict["verified"] is None
    assert verdict["unchecked"] == [{"claim": extra, "reason": "over the verification limit"}]


def test_citations_after_terminal_punctuation_are_removed_with_the_bad_sentence():
    answer = "The decoder uses global attention. [C1]"
    bad = qa.answer_claims(answer)[0][0]
    out, _, _ = run_repair(
        answer, verification(answer, [bad]), StubLLM({"SentenceRepairs": SentenceRepairs(sentences=[])})
    )
    assert out == REFUSAL


def test_targeted_search_uses_results_for_numbers_and_vectors_otherwise(monkeypatch):
    eng = engine(StubLLM({}), hits={"all": [hit("chunk_00002", "new local attention source", 0.9)]})
    calls = []

    def lookup(driver, **kwargs):
        calls.append(kwargs)
        return [ResultRow("FooNet", "Accuracy", "Bench", "", "88.5", "yes", source_chunks=["chunk_00001"])]

    monkeypatch.setattr(qa, "results_lookup", lookup)
    cm, ids = {}, {"R5": ["chunk_00009"]}
    found, kind = eng.repair_search("FooNet reaches 88.5 on the benchmark.", PLAN, cm, ids)
    assert kind == "results_lookup" and list(found) == ["R6"] and len(calls) == 1
    found, kind = eng.repair_search("The encoder uses local attention.", PLAN, cm, ids)
    assert kind == "vector" and "C1" in found


def test_default_flag_keeps_pipeline_unchanged_and_opt_in_adds_bounded_audit(monkeypatch):
    hits = {"all": [hit("chunk_00001", "The encoder uses local attention.", 0.9)]}
    llm = StubLLM(
        {
            "QueryPlan": PLAN,
            "text": "The encoder uses local attention [C1].",
            "Verdicts": qa.Verdicts(verdicts=[qa.ClaimVerdict(id=0, verdict="SUPPORTED", reason="yes")]),
        }
    )
    eng = engine(llm, hits=hits)
    monkeypatch.delenv("QA_REPAIR", raising=False)
    before = eng.answer_question("How does it work?", return_full=True)
    assert "repair" not in before["retrieval_meta"]
    count = len(llm.calls)
    monkeypatch.setenv("QA_REPAIR", "1")
    after = eng.answer_question("How does it work?", return_full=True)
    assert after["answer"] == before["answer"] and not after["retrieval_meta"]["repair"]["attempted"]
    assert len(llm.calls) - count == count


def test_repaired_pipeline_returns_new_sources_to_the_evaluator_and_citations(monkeypatch, tmp_path):
    monkeypatch.setenv("QA_REPAIR", "1")
    monkeypatch.setattr(qa, "SUMMARY_PATH", tmp_path / "no-summary")
    llm = StubLLM(
        {
            "QueryPlan": PLAN,
            "text": BAD,
            "SentenceRepairs": SentenceRepairs(
                sentences=[SentenceRepair(id=0, text="The encoder uses local attention [C2].")]
            ),
            "Verdicts": [
                qa.Verdicts(verdicts=[qa.ClaimVerdict(id=0, verdict="UNSUPPORTED", reason="wrong")]),
                qa.Verdicts(verdicts=[qa.ClaimVerdict(id=0, verdict="SUPPORTED", reason="yes")]),
            ],
        }
    )
    eng = engine(llm, hits={"all": [hit("chunk_00001", "The encoder uses local attention.", 0.9)]})
    got = eng.answer_question("How does the encoder work?", return_full=True)
    assert got["verified"] and "global" not in got["answer"]
    assert "[Ref: chunk_00001]" in got["answer"]
    assert "TARGETED REPAIR EVIDENCE" in got["context"] and "[C2]" in got["context"]
    assert got["retrieval_meta"]["repair"]["rewritten"] == 1
    assert [c["key"] for c in llm.calls] == ["QueryPlan", "text", "Verdicts", "SentenceRepairs", "Verdicts"]


def test_numeric_repair_uses_singular_lookup_parameters(monkeypatch):
    eng = engine(StubLLM({}))
    plan = qa.QueryPlan(
        entities=[],
        hypothetical_answer="",
        models=["FooNet"],
        metrics=["Accuracy"],
        datasets=["Bench"],
        settings=["test"],
    )
    called = []

    def lookup(driver, model=None, metric=None, dataset=None, setting=None, limit=200):
        called.append((model, metric, dataset, setting, limit))
        return []

    monkeypatch.setattr(qa, "results_lookup", lookup)
    assert eng.repair_search("FooNet scores 88.5 accuracy.", plan, {}, {}) == ({}, "results_lookup")
    assert called == [(["FooNet"], ["Accuracy"], ["Bench"], ["test"], 12)]


@pytest.mark.parametrize("finish", ["stop", "length"])
def test_repair_audit_records_retained_provider_completion(finish):
    from llm_client import LLMResult

    bad = qa.answer_claims(BAD)[0][0]
    parsed = SentenceRepairs(sentences=[SentenceRepair(id=0, text="The decoder uses sparse attention [C2].")])
    llm = StubLLM(
        {"SentenceRepairs": LLMResult(parsed.model_dump_json(), "repair-provider", parsed=parsed, finish_reason=finish)}
    )
    out, verdict, audit = run_repair(BAD, verification(BAD, [bad]), llm)
    assert "sparse attention" in out and verdict["verified"]
    assert audit["retained_completion"]["producer"] == "qa_repair"
    assert audit["retained_completion"]["complete"] is (finish == "stop")
