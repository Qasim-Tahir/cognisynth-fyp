"""
qa_engine_v2 (stage 4, /api/chat) with the LLM, encoder, reranker and Neo4j replaced:
reranking and truncation, graph and vector Cypher, context assembly and its size caps,
citations, empty retrieval, failure handling and the --serve worker loop.
"""

from __future__ import annotations

import io
import json
from decimal import Decimal

import pytest

import qa_engine_v2 as qa
from llm_client import LLMUnavailable
from summarize_v2 import GraphFact
from tests.fixtures.fakes import FakeEmbedder, FakeReranker, StubLLM, cypher_calls, neo4j_mock


def hit(cid: str, text: str, score: float, section: str = "Results", page=4, ctype: str = "text") -> dict:
    return {"id": cid, "text": text, "section": section, "page": page, "type": ctype, "score": score}


def engine(llm: StubLLM, hits=None, triples=None, reranker=None, driver=None) -> qa.QAEngine:
    """A QAEngine without __init__ (no model loading, no driver)."""
    eng = qa.QAEngine.__new__(qa.QAEngine)
    eng.llm, eng.reranker, eng.driver = llm, reranker, driver
    emb = FakeEmbedder(dim=8)
    eng.encoder = emb
    hits = hits or {}
    eng.vector_search_with_vector = lambda vec, top_k=20: [dict(h) for h in hits.get("all", [])][:top_k]
    eng.get_graph_neighborhood = lambda ents: list(triples or [])
    return eng


PLAN = qa.QueryPlan(entities=["FooNet"], hypothetical_answer="FooNet scores high.")


# ─────────────────────────────────────────────
# Reranking
# ─────────────────────────────────────────────
def test_rerank_reorders_by_cross_encoder_and_truncates():
    chunks = [hit(f"c{i}", f"passage {i}", score=1.0 - i / 10) for i in range(5)]
    rr = FakeReranker({"passage 3": 0.9, "passage 0": 0.5, "passage 4": 0.4})
    eng = engine(StubLLM({}), reranker=rr)
    out = eng.rerank_chunks("q", chunks, top_k=2)
    assert [c["id"] for c in out] == ["c3", "c0"] and out[0]["rerank_score"] == pytest.approx(0.9)
    assert [p for _, p in rr.calls[0]] == [f"Results: passage {i}" for i in range(5)]


def test_rerank_sends_at_most_the_pool_size_by_vector_score():
    chunks = [hit(f"c{i}", f"p{i}", score=i) for i in range(40)]
    rr = FakeReranker()
    engine(StubLLM({}), reranker=rr).rerank_chunks("q", chunks, top_k=3)
    assert len(rr.calls[0]) == qa.RERANK_POOL
    assert rr.calls[0][0][1] == "Results: p39"  # highest vector score first


def test_rerank_without_a_reranker_falls_back_to_vector_scores():
    chunks = [hit("a", "x", 0.2), hit("b", "y", 0.9), hit("c", "z", 0.5)]
    out = engine(StubLLM({})).rerank_chunks("q", chunks, top_k=2)
    assert [c["id"] for c in out] == ["b", "c"] and "rerank_score" not in out[0]


def test_rerank_of_nothing_is_nothing():
    assert engine(StubLLM({}), reranker=FakeReranker()).rerank_chunks("q", []) == []


@pytest.mark.xfail(
    strict=True,
    raises=IndexError,
    reason=(
        "Bug: rerank_chunks logs out[0]['rerank_score'] unconditionally, so top_k=0 raises IndexError "
        "instead of returning []. Unreachable today (TOP_K_FINAL is 6), but any caller passing 0 crashes."
    ),
)
def test_rerank_with_top_k_zero_returns_an_empty_list():
    assert engine(StubLLM({}), reranker=FakeReranker()).rerank_chunks("q", [hit("a", "x", 1.0)], top_k=0) == []


# ─────────────────────────────────────────────
# Cypher (mocked driver)
# ─────────────────────────────────────────────
def test_vector_search_queries_the_chunk_embeddings_index_with_parameters():
    driver, session = neo4j_mock(
        lambda q, p: [{"id": "c1", "text": "t", "section": "s", "page": 1, "type": "text", "score": 0.9}]
    )
    eng = qa.QAEngine.__new__(qa.QAEngine)
    eng.driver = driver
    rows = eng.vector_search_with_vector([0.1, 0.2], top_k=7)
    ((q, p),) = cypher_calls(session)
    assert q.startswith("CALL db.index.vector.queryNodes('chunk_embeddings', $k, $emb)")
    assert p == {"k": 7, "emb": [0.1, 0.2]} and rows[0]["id"] == "c1"


def test_graph_neighbourhood_matches_names_and_aliases_and_formats_edges():
    def rows(q, p):
        assert p == {"ent": "MoE"}
        if "(e)-[]-(n1:Entity)" in q:
            return [{"src": "MoE", "rel": "USES", "tgt": "Router", "value": None, "dataset": None, "setting": None}]
        return [
            {"src": "FooNet", "rel": "SCORED_ON", "tgt": "accuracy", "value": "97.3", "dataset": "Fox", "setting": ""},
            {"src": "FooNet", "rel": "SCORED_ON", "tgt": "accuracy", "value": "97.3", "dataset": "Fox", "setting": ""},
        ]

    driver, session = neo4j_mock(rows)
    eng = qa.QAEngine.__new__(qa.QAEngine)
    eng.driver = driver
    triples = eng.get_graph_neighborhood(["MoE"])
    assert triples == ["FooNet -[SCORED_ON]-> accuracy (value=97.3, dataset=Fox)", "MoE -[USES]-> Router"]
    q, _ = cypher_calls(session)[0]
    assert "toLower(e.name) CONTAINS toLower($ent)" in q and "WHERE toLower(a) = toLower($ent)" in q


def test_graph_neighbourhood_facts_carry_source_chunks_and_metric_direction():
    edge = {
        "src": "FooNet",
        "rel": "SCORED_ON",
        "tgt": "edit distance",
        "value": "0.05",
        "dataset": "Fox",
        "setting": "",
        "hib": "no",
    }
    driver, session = neo4j_mock(
        lambda q, p: (
            [{**edge, "chunks": ["chunk_00007"]}]
            if "(n1:Entity)" not in q
            else [{**edge, "chunks": ["chunk_00003", "chunk_00007"]}]
        )
    )
    eng = qa.QAEngine.__new__(qa.QAEngine)
    eng.driver = driver
    (fact,) = eng.get_graph_neighborhood(["FooNet"])
    assert fact == "FooNet -[SCORED_ON]-> edit distance (value=0.05, dataset=Fox, lower is better)"
    assert fact.chunks == ("chunk_00003", "chunk_00007")  # both hops' edges, merged and in document order
    assert all("coalesce(r.source_chunks, []) AS chunks" in q for q, _ in cypher_calls(session))
    # kg_v2 sets higher_is_better on every edge; only a score shows it
    uses = {"src": "FooNet", "rel": "USES", "tgt": "MoE", "hib": "yes"}
    assert qa.QAEngine._format_edge(uses) == "FooNet -[USES]-> MoE"


def test_a_graph_edge_two_tables_report_lists_each_value_with_its_table():
    edge = {
        "src": "Ours - det",
        "rel": "SCORED_ON",
        "tgt": "DP",
        "value": "9.93 ± 1.67",
        "dataset": "GERMAN",
        "values": ["9.93 ± 1.67", "2.89 ± 1.61"],
        "value_tables": ["Table 4", "Table 5"],
        "hib": "no",
        "chunks": ["chunk_00097"],
    }
    assert qa.QAEngine._format_edge(edge) == (
        "Ours - det -[SCORED_ON]-> DP (dataset=GERMAN, values by table: 9.93 ± 1.67 [Table 4] | "
        "2.89 ± 1.61 [Table 5], give each value with its table, source chunks=chunk_00097, lower is better)"
    )


def test_graph_neighbourhood_without_entities_does_not_touch_neo4j():
    driver, session = neo4j_mock()
    eng = qa.QAEngine.__new__(qa.QAEngine)
    eng.driver = driver
    assert eng.get_graph_neighborhood([]) == [] and not session.run.called


# ─────────────────────────────────────────────
# Query plan
# ─────────────────────────────────────────────
def test_plan_query_drops_one_character_entities_and_quotes():
    plan = qa.QueryPlan(entities=['"FooNet"', "x", " Fox "], hypothetical_answer="h")
    eng = engine(StubLLM({"QueryPlan": plan}))
    assert eng.plan_query("q").entities == ["FooNet", "Fox"]


def test_plan_query_failure_degrades_to_none():
    assert engine(StubLLM({"QueryPlan": LLMUnavailable("quota")})).plan_query("q") is None


# ─────────────────────────────────────────────
# Answering: context assembly, truncation, citations
# ─────────────────────────────────────────────
def _answer_llm(answer: str, verdicts=None) -> StubLLM:
    return StubLLM({"QueryPlan": PLAN, "text": answer, "Verdicts": qa.Verdicts(verdicts=verdicts or [])})


def test_context_has_summary_graph_and_labelled_chunks_in_rerank_order(tmp_path, monkeypatch):
    summary = tmp_path / "paper_summary.md"
    summary.write_text("S" * 5000)
    monkeypatch.setattr(qa, "SUMMARY_PATH", summary)
    hits = {
        "all": [
            hit("chunk_00002", "Second [KV: a=1] text " + "y" * 3000, 0.5),
            hit("chunk_00001", "First text", 0.9, page=None),
        ]
    }
    triples = [f"t{i}" for i in range(30)]
    llm = _answer_llm("First [C1]. Second [C2].")
    r = engine(llm, hits, triples).answer_question("q?", return_full=True)
    ctx = r["context"]
    sections = ctx.split("\n\n")
    assert sections[0] == "### PAPER SUMMARY\n" + "S" * qa.MAX_SUMMARY_CHARS  # truncated
    assert sections[1] == "### KNOWLEDGE GRAPH DATA\n" + "\n".join(
        f"[G{i}] {t}" for i, t in enumerate(triples[: qa.MAX_TRIPLES], 1)
    )  # capped and labelled
    assert sections[2] == "### RELEVANT PAPER CHUNKS"
    assert sections[3] == "[C1] (Results) First text"  # page None omitted
    assert sections[4].startswith("[C2] (Results, p.4) Second  text") and "[KV:" not in sections[4]
    assert len(sections[4]) == len("[C2] (Results, p.4) ") + qa.MAX_CHUNK_CHARS  # chunk truncated
    answer_call = next(c for c in llm.calls if c["key"] == "text")
    assert answer_call["prompt"] == f"QUESTION: q?\n\nCONTEXT:\n{ctx}\n\nANSWER:"
    assert answer_call["system"] == qa.ANSWER_SYSTEM and answer_call["temperature"] == 0.3
    assert r["answer"] == "First [Ref: chunk_00001]. Second [Ref: chunk_00002]."


def test_a_cited_graph_fact_is_verified_against_its_source_chunks_and_rendered_as_them(tmp_path, monkeypatch):
    monkeypatch.setattr(qa, "SUMMARY_PATH", tmp_path / "none.md")
    fact = GraphFact("FooNet -[SCORED_ON]-> accuracy (value=97.3, dataset=Fox)", ["chunk_00004", "chunk_00011"])
    ok = qa.Verdicts(verdicts=[qa.ClaimVerdict(id=0, verdict="SUPPORTED", reason="ok")])
    llm = StubLLM({"QueryPlan": PLAN, "text": "FooNet reaches 97.3 accuracy on Fox [G1].", "Verdicts": ok})
    hits = {"all": [hit("chunk_00004", "Table 2: FooNet — Fox / accuracy: 97.3", 0.9, ctype="table")]}
    eng = engine(llm, hits, triples=[fact])
    fetched = []
    eng.chunk_texts = lambda ids: fetched.append(ids) or {"chunk_00011": "FooNet reaches 97.3% on Fox."}
    r = eng.answer_question("q", return_full=True)
    assert fetched == [["chunk_00011"]]  # chunk_00004 was already retrieved; only the other one is read
    (prompt,) = llm.prompts("Verdicts")
    assert "Knowledge graph fact:" not in prompt
    assert "SOURCE: Table 2: FooNet" in prompt
    assert "Table 2: FooNet — Fox / accuracy: 97.3" in prompt and "FooNet reaches 97.3% on Fox." in prompt
    assert r["verified"] is True
    assert r["answer"] == "FooNet reaches 97.3 accuracy on Fox [Ref: chunk_00004] [Ref: chunk_00011]."


def test_an_unsupported_graph_citation_is_flagged_with_its_chunk_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(qa, "SUMMARY_PATH", tmp_path / "none.md")
    bad = qa.Verdicts(verdicts=[qa.ClaimVerdict(id=0, verdict="UNSUPPORTED", reason="different value")])
    llm = StubLLM({"QueryPlan": PLAN, "text": "FooNet reaches 99.1 accuracy on Fox [G1][C1].", "Verdicts": bad})
    fact = GraphFact("FooNet -[SCORED_ON]-> accuracy (value=97.3)", ["chunk_00011"])
    eng = engine(llm, {"all": [hit("chunk_00002", "text", 0.9)]}, triples=[fact])
    eng.chunk_texts = lambda ids: {}
    r = eng.answer_question("q", return_full=True)
    assert r["verified"] is False and r["flags"][0]["chunk_id"] == "chunk_00011,chunk_00002"


def test_answer_without_summary_or_graph_has_only_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(qa, "SUMMARY_PATH", tmp_path / "missing.md")
    r = engine(_answer_llm("x [C1]."), {"all": [hit("c1", "t", 0.9)]}).answer_question("q", return_full=True)
    assert r["context"].startswith("### RELEVANT PAPER CHUNKS")


def test_hyde_and_raw_query_hits_are_pooled_keeping_the_best_score(tmp_path, monkeypatch):
    monkeypatch.setattr(qa, "SUMMARY_PATH", tmp_path / "none.md")
    calls = []
    eng = engine(_answer_llm("ok"))
    pools = {"hyde": [hit("a", "A", 0.4), hit("b", "B", 0.8)], "raw": [hit("a", "A", 0.9)]}
    eng.embed = lambda text: "hyde" if text == PLAN.hypothetical_answer else "raw"
    eng.vector_search_with_vector = lambda vec, top_k=20: calls.append(vec) or [dict(h) for h in pools[vec]]
    r = eng.answer_question("q", return_full=True)
    assert calls == ["hyde", "raw"] and r["retrieval_meta"]["chunks_fetched"] == 2
    assert r["retrieval_meta"]["hyde_used"] is True
    assert "[C1] (Results, p.4) A" in r["context"]  # a: 0.9 beats b: 0.8


def test_retrieval_returning_nothing_still_answers(tmp_path, monkeypatch):
    monkeypatch.setattr(qa, "SUMMARY_PATH", tmp_path / "none.md")
    llm = StubLLM({"QueryPlan": LLMUnavailable("down"), "text": "The context does not cover this."})
    r = engine(llm, hits={"all": []}).answer_question("q", return_full=True)
    assert r["answer"] == "The context does not cover this."
    assert r["verified"] is None and r["flags"] == []  # nothing was checked
    assert r["checks"] == {"claims": 1, "supported": 0, "flagged": 0, "unchecked": 1}
    assert r["unchecked"] == [{"claim": "The context does not cover this.", "reason": "no citation"}]
    meta = r["retrieval_meta"]
    assert meta == {
        "resolved_question": "q",
        "conversation_turns": 0,
        "config": qa.QAConfig().as_dict(),
        "model_settings": {
            "answer_max_tokens": qa.ANSWER_MAX_TOKENS,
            "plan_max_tokens": qa.PLAN_MAX_TOKENS,
            "models": None,
            "profiles": {},
            "temperature": 0.3,
        },
        "graph_triples": 0,
        "chunks_fetched": 0,
        "chunks_after_rerank": 0,
        "top_rerank_score": 0,
        "hyde_used": False,
        "row_conflicts_repaired": 0,
        "model": "stub:model",
    }


def test_answer_question_return_shapes(tmp_path, monkeypatch):
    monkeypatch.setattr(qa, "SUMMARY_PATH", tmp_path / "none.md")
    eng = engine(_answer_llm("ok"), {"all": [hit("c", "t", 1.0)]})
    assert eng.answer_question("q") == "ok"
    answer, ctx = eng.answer_question("q", return_context=True)
    assert answer == "ok" and ctx.startswith("### RELEVANT")


def test_answer_generation_failure_propagates(tmp_path, monkeypatch):
    monkeypatch.setattr(qa, "SUMMARY_PATH", tmp_path / "none.md")
    eng = engine(StubLLM({"QueryPlan": PLAN, "text": LLMUnavailable("all down")}), {"all": [hit("c", "t", 1)]})
    with pytest.raises(LLMUnavailable):
        eng.answer_question("q")


def test_row_conflict_in_a_table_answer_triggers_one_repair(tmp_path, monkeypatch):
    monkeypatch.setattr(qa, "SUMMARY_PATH", tmp_path / "none.md")
    table = (
        "Table 3: Edit distances.\nColumns: Model | Tokens | English / overall\n"
        "Small — Tokens: 100; English / overall: 0.221\nLarge — Tokens: 400; English / overall: 0.138"
    )
    llm = _answer_llm("x")
    llm.replies["text"] = [
        "With only 100 vision tokens it yields 0.138 [C1].",
        "The Large mode (400 tokens) reaches 0.138 [C1].",
    ]
    r = engine(llm, {"all": [hit("chunk_00005", table, 0.9, ctype="table")]}).answer_question("q", return_full=True)
    assert r["retrieval_meta"]["row_conflicts_repaired"] == 1
    assert r["answer"] == "The Large mode (400 tokens) reaches 0.138 [Ref: chunk_00005]."
    assert "different table rows" in llm.prompts("text")[1]


# ─────────────────────────────────────────────
# Verification
# ─────────────────────────────────────────────
def test_verification_flags_unsupported_and_unknown_labels():
    llm = StubLLM({"Verdicts": qa.Verdicts(verdicts=[qa.ClaimVerdict(id=0, verdict="UNSUPPORTED", reason="no")])})
    eng = engine(llm)
    res = eng.verify_faithfulness("FooNet wins on Fox [C1]. BarNet loses badly [C9].", {"C1": "FooNet wins."})
    assert res["verified"] is False
    reasons = sorted(f["reason"] for f in res["flags"])
    assert reasons[0].startswith("UNVERIFIABLE") and reasons[1] == "no"


def test_an_answer_without_citations_is_unchecked_not_verified():
    res = engine(StubLLM({})).verify_faithfulness("FooNet beats every baseline on Fox.", {})
    assert res == {
        "verified": None,
        "flags": [],
        "unchecked": [{"claim": "FooNet beats every baseline on Fox.", "reason": "no citation"}],
        "checks": {"claims": 1, "supported": 0, "flagged": 0, "unchecked": 1},
    }


def test_an_answer_with_no_claims_is_not_verified():
    res = engine(StubLLM({})).verify_faithfulness("Yes.\n\n## Results:\n[C1]", {"C1": "x"})
    assert res["verified"] is None and res["checks"]["claims"] == 0


def test_verified_only_when_every_claim_is_supported():
    ok = qa.ClaimVerdict(id=0, verdict="SUPPORTED", reason="ok")
    llm = StubLLM({"Verdicts": qa.Verdicts(verdicts=[ok])})
    res = engine(llm).verify_faithfulness("FooNet wins on Fox [C1].", {"C1": "FooNet wins on Fox."})
    assert res["verified"] is True and res["checks"] == {"claims": 1, "supported": 1, "flagged": 0, "unchecked": 0}
    # the same supported claim next to an uncited one is no longer "verified"
    res = engine(llm).verify_faithfulness(
        "FooNet wins on Fox [C1]. It also runs twice as fast as BarNet.", {"C1": "FooNet wins on Fox."}
    )
    assert res["verified"] is None and res["checks"]["supported"] == 1
    assert res["unchecked"] == [{"claim": "It also runs twice as fast as BarNet.", "reason": "no citation"}]


def test_a_missing_verdict_is_unchecked_not_supported():
    only_first = qa.Verdicts(verdicts=[qa.ClaimVerdict(id=0, verdict="SUPPORTED", reason="ok")])
    res = engine(StubLLM({"Verdicts": only_first})).verify_faithfulness(
        "FooNet wins on Fox [C1]. BarNet loses on Fox [C1].", {"C1": "FooNet wins, BarNet loses."}
    )
    assert res["verified"] is None
    assert res["unchecked"] == [{"claim": "BarNet loses on Fox.", "reason": "no verdict from the checking model"}]


def test_flagged_and_unchecked_claims_are_reported_together():
    bad = qa.Verdicts(verdicts=[qa.ClaimVerdict(id=0, verdict="UNSUPPORTED", reason="wrong number")])
    res = engine(StubLLM({"Verdicts": bad})).verify_faithfulness(
        "FooNet scores 99 on Fox [C1]. The authors call this a breakthrough result.", {"C1": "FooNet scores 97."}
    )
    assert res["verified"] is False
    assert res["checks"] == {"claims": 2, "supported": 0, "flagged": 1, "unchecked": 1}


def test_verification_llm_failure_is_unknown_not_false():
    eng = engine(StubLLM({"Verdicts": LLMUnavailable("quota")}))
    res = eng.verify_faithfulness("FooNet wins on Fox [C1].", {"C1": "x"})
    assert res["verified"] is None
    assert res["unchecked"] == [{"claim": "FooNet wins on Fox.", "reason": "checking model unavailable"}]


def test_verification_caps_the_number_of_claims():
    answer = " ".join(f"Claim number {i} holds here [C1]." for i in range(20))
    llm = StubLLM({"Verdicts": qa.Verdicts(verdicts=[])})
    res = engine(llm).verify_faithfulness(answer, {"C1": "src"})
    prompts = llm.prompts("Verdicts")
    assert len(prompts) == qa.MAX_VERIFY_CALLS
    assert all(p.count("CLAIM:") == qa.MAX_CLAIMS for p in prompts)
    limit = qa.MAX_CLAIMS * qa.MAX_VERIFY_CALLS
    over = [u for u in res["unchecked"] if u["reason"] == "over the verification limit"]
    assert [u["claim"] for u in over] == [f"Claim number {i} holds here." for i in range(limit, 20)]
    assert res["checks"]["unchecked"] == 20 and res["verified"] is None  # no verdicts came back


def test_answer_claims_count_uncited_sentences_but_not_headings_or_lead_ins():
    answer = "## Results\n**Main numbers:**\n- FooNet scores 97.3 on Fox [C1].\n- It is also far cheaper to run.\nYes."
    assert qa.answer_claims(answer) == [("FooNet scores 97.3 on Fox.", ["C1"]), ("It is also far cheaper to run.", [])]
    assert qa.cited_claims(answer) == [("FooNet scores 97.3 on Fox.", ["C1"])]


def test_citation_labels_keep_their_kind():
    assert qa.normalise_citations("A 【G2†L1】 B 【3】.") == "A [G2] B [C3]."
    assert qa.cited_claims("FooNet wins on Fox [G1, 2][C3].") == [("FooNet wins on Fox.", ["G1", "G2", "C3"])]


@pytest.mark.parametrize(
    ("answer", "labels", "rendered"),
    [
        ("A [C1][C2].", {"C1": "x1", "C2": "x2"}, "A [Ref: x1] [Ref: x2]."),
        ("A [C1, C1].", {"C1": "x1"}, "A [Ref: x1]."),
        ("A [C7].", {"C1": "x1"}, "A."),  # unknown label dropped
        ("A [Ref: C1].", {"C1": "x1"}, "A [Ref: x1]."),
        ("A [G1][C1].", {"C1": "x1", "G1": ["x2", "x1"]}, "A [Ref: x2] [Ref: x1]."),
        ("A [G1, 2].", {"G1": ["x1"], "G2": ["x2"]}, "A [Ref: x1] [Ref: x2]."),
        ("A [G1].", {"G1": []}, "A."),  # a graph fact without source chunks
    ],
)
def test_render_citations(answer, labels, rendered):
    assert qa.render_citations(answer, labels) == rendered


# ─────────────────────────────────────────────
# --serve worker loop (server.js talks JSON lines to it)
# ─────────────────────────────────────────────
class _ServeEngine:
    def answer_question(self, question, return_full=False):
        if question == "quota":
            raise LLMUnavailable("exhausted")
        if question == "boom":
            raise ValueError("bad thing")
        return {
            "answer": f"A: {question}",
            "verified": True,
            "flags": [],
            "context": "secret context",
            "retrieval_meta": {},
        }


def test_serve_answers_each_line_and_survives_errors(monkeypatch, capsys):
    monkeypatch.setattr(qa.QAEngine, "get_instance", classmethod(lambda cls: _ServeEngine()))
    lines = [
        json.dumps({"id": 1, "question": "hi"}),
        "",
        "not json",
        json.dumps({"id": 3, "question": "quota"}),
        json.dumps({"id": 4, "question": "boom"}),
        json.dumps({"id": 5}),
    ]
    monkeypatch.setattr(qa.sys, "stdin", io.StringIO("\n".join(lines) + "\n"))
    qa.serve()
    out = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert out[0] == {"ready": True}
    assert out[1] == {"id": 1, "answer": "A: hi", "verified": True, "flags": [], "retrieval_meta": {}}
    assert out[2]["id"] is None and out[2]["error"].startswith("JSONDecodeError")
    assert out[3] == {"id": 3, "error": "No language model is available right now (rate limit or quota)."}
    assert out[4] == {"id": 4, "error": "ValueError: bad thing"}
    assert out[5]["id"] == 5 and out[5]["error"].startswith("KeyError")
    assert all("context" not in o for o in out)  # the prompt context never leaves the worker


# ─────────────────────────────────────────────
# Routing (FYP-18): plan fields, [R#] evidence, QA_ROUTING
# ─────────────────────────────────────────────
def test_a_plan_without_the_routing_fields_is_a_factual_plan_with_empty_slots():
    plan = qa.QueryPlan.model_validate({"entities": ["FooNet"], "hypothetical_answer": "h"})
    assert plan.question_type == "factual" and plan.models == [] and plan.settings == []
    assert plan.ablation == qa.AblationPair(full="", ablated="")


def test_plan_validation_is_lenient_about_the_routing_fields():
    plan = qa.QueryPlan.model_validate(
        {
            "entities": [],
            "hypothetical_answer": "h",
            "question_type": "Numeric-Lookup",  # unknown → factual
            "models": "FooNet",  # a string → a list
            "metrics": None,
            "datasets": ["MMLU", "", 7],
            "ablation": ["FooNet", "FooNet w/o MoE"],
        }
    )
    assert plan.question_type == "factual" and plan.models == ["FooNet"] and plan.metrics == []
    assert plan.datasets == ["MMLU", "7"] and plan.ablation.ablated == "FooNet w/o MoE"
    typed = {"entities": [], "hypothetical_answer": "h", "question_type": " Ablation "}
    assert qa.QueryPlan.model_validate(typed).question_type == "ablation"


def test_the_plan_schema_has_no_defaults_and_requires_every_field():
    from llm_client import strict_json_schema

    schema = strict_json_schema(qa.QueryPlan)
    assert schema["required"] == ["entities", "hypothetical_answer", "standalone_question", "question_type", "models", "metrics",
                                  "datasets", "settings", "ablation", "exclude", "sub_questions"]  # fmt: skip
    assert "default" not in json.dumps(qa.QueryPlan.model_json_schema()) and "description" not in schema
    assert schema["properties"]["question_type"]["enum"] == list(qa.QUESTION_TYPES)


def test_plan_prompt_asks_for_the_type_and_slots_in_the_same_call():
    llm = StubLLM({"QueryPlan": PLAN})
    engine(llm).plan_query("Which mode scores best?")
    (call,) = llm.calls
    assert "question_type" in call["prompt"] and "ablation" in call["prompt"] and "settings" in call["prompt"]


SCORES = [
    {"model": "FooNet", "metric": "accuracy", "dataset": "MMLU", "setting": "5-shot", "value": "88.5",
     "values": ["88.5"], "hib": "yes", "table": "Table 3", "group": "", "pages": [12], "chunks": ["chunk_00040"]},
    {"model": "FooNet w/o MoE", "metric": "accuracy", "dataset": "MMLU", "setting": "5-shot", "value": "85.2",
     "values": ["85.2"], "hib": "yes", "table": "Table 3", "group": "", "pages": [12], "chunks": ["chunk_00052"]},
]  # fmt: skip
CHUNK_TEXT = {"chunk_00040": "Table 3: FooNet — MMLU / 5-shot: 88.5", "chunk_00052": "Table 5: w/o MoE — MMLU: 85.2"}


def _graph(scores=SCORES):
    """A fake driver: SCORED_ON lookups return `scores`, chunk reads return CHUNK_TEXT."""

    def rows(q, p):
        if "SCORED_ON" in q:
            return [dict(s) for s in scores]
        if "MATCH (c:Chunk)" in q:
            return [{"id": i, "text": CHUNK_TEXT[i]} for i in p["ids"] if i in CHUNK_TEXT]
        return []

    return neo4j_mock(rows)


def _plan(qtype, **kw):
    fields = {"entities": [], "hypothetical_answer": "FooNet is good.", "question_type": qtype, **kw}
    return qa.QueryPlan.model_validate(fields)


def _routed(qtype, answer, verdicts=(), scores=SCORES, **plan_kw):
    ok = [qa.ClaimVerdict(id=i, verdict=v, reason="r") for i, v in enumerate(verdicts)]
    llm = StubLLM({"QueryPlan": _plan(qtype, **plan_kw), "text": answer, "Verdicts": qa.Verdicts(verdicts=ok)})
    driver, session = _graph(scores)
    eng = engine(llm, {"all": [hit("chunk_00001", "FooNet uses a mixture of experts.", 0.9)]}, driver=driver)
    return eng.answer_question("How does FooNet with and without MoE score on MMLU?", return_full=True), llm, session


def test_lookup_rows_are_r_labelled_evidence_next_to_the_normal_context(tmp_path, monkeypatch):
    monkeypatch.setattr(qa, "SUMMARY_PATH", tmp_path / "none.md")
    r, llm, session = _routed("lookup", "FooNet scores 88.5 on MMLU [R1]. It uses experts [C1].",
                              ["SUPPORTED", "SUPPORTED"], models=["FooNet"])  # fmt: skip
    sections = r["context"].split("\n\n")
    assert sections[0] == (
        "### RESULTS FROM THE TABLES (looked up by code)\n"
        "[R1] FooNet — accuracy on MMLU (5-shot): 88.5 (higher is better; Table 3, p.12)\n"
        "[R2] FooNet w/o MoE — accuracy on MMLU (5-shot): 85.2 (higher is better; Table 3, p.12)"
    )
    assert "[C1] (Results, p.4) FooNet uses a mixture of experts." in r["context"]  # vector context kept
    answer_call = next(c for c in llm.calls if c["key"] == "text")
    assert answer_call["system"] == qa.ANSWER_SYSTEM + qa.RESULTS_RULES
    assert r["answer"] == "FooNet scores 88.5 on MMLU [Ref: chunk_00040]. It uses experts [Ref: chunk_00001]."
    assert r["route"] == {"question_type": "lookup", "route": "lookup", "enabled": True, "rows_found": 2,
                          "rows": 2, "computed": 0}  # fmt: skip
    assert r["results"][0]["label"] == "R1" and r["results"][0]["source_chunks"] == ["chunk_00040"]
    assert r["verified"] is True and len(llm.calls) == 3  # plan, answer, verify: no extra LLM call
    assert any(p.get("models") == ["foonet"] for _, p in cypher_calls(session))


def test_a_cited_r_label_is_verified_against_its_rows_source_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(qa, "SUMMARY_PATH", tmp_path / "none.md")
    r, llm, session = _routed("lookup", "FooNet scores 88.5 on MMLU [R1].", ["SUPPORTED"], models=["FooNet"])
    (prompt,) = llm.prompts("Verdicts")
    assert "Results table row (looked up by code):" not in prompt
    assert "SOURCE: Table 3: FooNet — MMLU / 5-shot: 88.5" in prompt
    assert "Table 3: FooNet — MMLU / 5-shot: 88.5" in prompt  # the source chunk, read from Neo4j
    reads = [p for q, p in cypher_calls(session) if "MATCH (c:Chunk)" in q]
    assert reads == [{"ids": ["chunk_00040"]}]  # only the cited row's chunk
    assert r["verified"] is True


def test_an_unsupported_r_claim_is_flagged_with_its_chunk_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(qa, "SUMMARY_PATH", tmp_path / "none.md")
    r, _, _ = _routed("ablation", "Removing MoE costs 9 points [R1].", ["UNSUPPORTED"],
                      ablation={"full": "FooNet", "ablated": "FooNet w/o MoE"})  # fmt: skip
    assert r["verified"] is False and r["flags"][0]["chunk_id"] == "chunk_00040,chunk_00052"


def test_comparison_adds_a_computed_ranking(tmp_path, monkeypatch):
    monkeypatch.setattr(qa, "SUMMARY_PATH", tmp_path / "none.md")
    r, _, _ = _routed("comparison", "FooNet is best [R1].", ["SUPPORTED"], metrics=["accuracy"])
    assert (
        "[R1] Ranking (computed) on accuracy on MMLU (5-shot), higher is better: FooNet 88.5 > FooNet w/o MoE 85.2."
        in r["context"]
    )
    assert r["route"]["route"] == "comparison" and r["route"]["computed"] == 1
    assert r["results"][0]["kind"] == "comparison" and r["results"][0]["best"] == ["FooNet"]
    assert r["answer"] == "FooNet is best [Ref: chunk_00040] [Ref: chunk_00052]."


def test_best_under_100_tokens_ranks_the_settings_that_meet_the_condition(tmp_path, monkeypatch):
    """FYP-23's motivating question, with DeepSeek-OCR rows as the round-4 graph stores them."""
    monkeypatch.setattr(qa, "SUMMARY_PATH", tmp_path / "none.md")
    fox = {"model": "DeepSeek-OCR", "metric": "Precision", "dataset": "Fox", "values": [], "hib": "yes",
           "table": "Table 2", "group": "", "pages": [10], "chunks": ["chunk_00041"]}  # fmt: skip
    scores = [
        {**fox, "setting": f"Vision Tokens={n}; Text Tokens 600-700", "value": v}
        for n, v in (("64", "96.5%"), ("100", "98.5%"), ("256", "99.1%"))
    ]
    r, _, session = _routed("comparison", "100 vision tokens is best [R1].", ["SUPPORTED"], scores=scores,
                            settings=["under 100 tokens"])  # fmt: skip
    assert r["context"].splitlines()[1] == (
        "[R1] Ranking (computed) on Precision on Fox, across settings matching 'under 100 tokens', higher is "
        "better: DeepSeek-OCR [Vision Tokens=100; Text Tokens 600-700] 98.5% > "
        "DeepSeek-OCR [Vision Tokens=64; Text Tokens 600-700] 96.5%. "
        "Best: DeepSeek-OCR [Vision Tokens=100; Text Tokens 600-700]. Difference (computed): DeepSeek-OCR [Vision Tokens=100; Text Tokens 600-700] minus "
        "DeepSeek-OCR [Vision Tokens=64; Text Tokens 600-700] = +2.0 (+2.1% relative to "
        "DeepSeek-OCR [Vision Tokens=64; Text Tokens 600-700]); DeepSeek-OCR [Vision Tokens=64; Text Tokens 600-700] "
        "minus DeepSeek-OCR [Vision Tokens=100; Text Tokens 600-700] = -2.0 (-2.0% relative to "
        "DeepSeek-OCR [Vision Tokens=100; Text Tokens 600-700])."
    )
    assert "256" not in r["context"].split("### RELEVANT PAPER CHUNKS")[0]
    assert r["route"] == {"question_type": "comparison", "route": "comparison", "enabled": True, "rows_found": 2,
                          "rows": 2, "computed": 1}  # fmt: skip
    ((_, params),) = [(q, p) for q, p in cypher_calls(session) if "SCORED_ON" in q and not _vocabulary_read(q)]
    assert params == {"limit": 200}  # the condition is matched in code, not in the query
    assert r["answer"] == "100 vision tokens is best [Ref: chunk_00041]."


def test_ablation_adds_the_difference_computed_in_code(tmp_path, monkeypatch):
    monkeypatch.setattr(qa, "SUMMARY_PATH", tmp_path / "none.md")
    r, llm, _ = _routed("ablation", "Removing MoE lowers MMLU by 3.3 [R1].", ["SUPPORTED"],
                        ablation={"full": "FooNet", "ablated": "FooNet w/o MoE"})  # fmt: skip
    line = r["context"].splitlines()[1]
    assert line == (
        "[R1] Ablation (computed) on accuracy on MMLU (5-shot): from FooNet (88.5) to FooNet w/o MoE (85.2), "
        "a change of -3.3 (-3.7% relative); higher is better, so the ablated variant is worse."
    )
    res = r["results"][0]
    assert (res["kind"], res["absolute"], res["relative"], res["effect"]) == ("ablation", -3.3, -3.7, "worse")
    assert "Ablation (computed)" not in llm.prompts("Verdicts")[0]
    assert "Table 5: w/o MoE" in llm.prompts("Verdicts")[0]
    assert "do not redo" in next(c for c in llm.calls if c["key"] == "text")["system"]


def test_conflicting_rows_reach_the_prompt_as_conflicts(tmp_path, monkeypatch):
    monkeypatch.setattr(qa, "SUMMARY_PATH", tmp_path / "none.md")
    scores = [{**SCORES[0], "values": ["88.5", "88.1"]}]
    r, _, _ = _routed("lookup", "ok", scores=scores, models=["FooNet"])
    assert "conflict: multiple_values: 88.5 | 88.1) — conflicting observations, report every value" in r["context"]
    assert r["results"][0]["conflicts"] == ["multiple_values: 88.5 | 88.1"]


def _default_path(r, llm):
    assert "### RESULTS" not in r["context"] and r["results"] == []
    assert next(c for c in llm.calls if c["key"] == "text")["system"] == qa.ANSWER_SYSTEM
    assert r["context"].startswith("### RELEVANT PAPER CHUNKS")


def test_no_rows_found_takes_todays_path(tmp_path, monkeypatch):
    monkeypatch.setattr(qa, "SUMMARY_PATH", tmp_path / "none.md")
    r, llm, _ = _routed("lookup", "ok", scores=[], models=["QuxNet"])
    _default_path(r, llm)
    assert r["route"] == {"question_type": "lookup", "route": "default", "enabled": True, "rows_found": 0,
                          "rows": 0, "computed": 0}  # fmt: skip


def test_qa_routing_0_takes_todays_path_without_reading_results(tmp_path, monkeypatch):
    monkeypatch.setattr(qa, "SUMMARY_PATH", tmp_path / "none.md")
    monkeypatch.setenv("QA_ROUTING", "0")
    r, llm, session = _routed("lookup", "ok", models=["FooNet"])
    _default_path(r, llm)
    assert not any("SCORED_ON" in q for q, _ in cypher_calls(session))
    assert r["route"]["enabled"] is False and r["route"]["question_type"] == "lookup"


def test_a_plan_without_routing_fields_takes_todays_path(tmp_path, monkeypatch):
    monkeypatch.setattr(qa, "SUMMARY_PATH", tmp_path / "none.md")
    llm = _answer_llm("ok")  # PLAN has entities and HyDE only
    driver, session = _graph()
    r = engine(llm, {"all": [hit("c1", "t", 0.9)]}, driver=driver).answer_question("q", return_full=True)
    _default_path(r, llm)
    assert r["route"]["question_type"] == "factual"
    assert not any("SCORED_ON" in q and not _vocabulary_read(q) for q, _ in cypher_calls(session))


def _vocabulary_read(query: str) -> bool:
    """results_lookup.result_vocabulary's read: the plan call's names, not a results lookup."""
    return "count(*) AS n" in query


def test_plan_prompt_lists_the_results_tables_names():
    llm = StubLLM({"QueryPlan": PLAN})
    rows = [{"model": "Ours - det", "metric": "DP", "dataset": "GERMAN", "n": 4},
            {"model": "Ours - sto", "metric": "DP", "dataset": "GERMAN", "n": 2}]  # fmt: skip
    driver, _session = neo4j_mock(lambda q, p: rows if _vocabulary_read(q) else [])
    engine(llm, driver=driver).plan_query("How much larger is the stochastic classifier's DP bound?")
    (call,) = llm.calls
    assert "NAMES PRINTED IN THIS PAPER'S RESULTS TABLES" in call["prompt"]
    assert "models: Ours - det; Ours - sto\nmetrics: DP\ndatasets: GERMAN" in call["prompt"]


def test_plan_prompt_has_no_names_without_routing_rows_or_neo4j():
    def prompt(driver):
        llm = StubLLM({"QueryPlan": PLAN})
        engine(llm, driver=driver).plan_query("q")
        return llm.calls[0]["prompt"]

    assert "RESULTS TABLES" not in prompt(None)
    assert "RESULTS TABLES" not in prompt(neo4j_mock()[0])  # no rows
    broken, session = neo4j_mock()
    session.run.side_effect = RuntimeError("Neo4j down")
    assert "RESULTS TABLES" not in prompt(broken)  # the plan is still made
    rows = [{"model": "FooNet", "metric": "accuracy", "dataset": "MMLU", "n": 1}]
    eng = engine(StubLLM({"QueryPlan": PLAN}), driver=neo4j_mock(lambda q, p: rows)[0])
    eng._active_config = qa.QAConfig(results_routing=False)
    eng.plan_query("q")
    assert "RESULTS TABLES" not in eng.llm.calls[0]["prompt"]


def test_plan_drops_a_listed_variant_the_question_does_not_ask_about():
    rows = [{"model": m, "metric": "accuracy", "dataset": "", "n": 1}
            for m in ("PaperTalker", "PaperTalker (w/o Par.)", "PaperTalker (w/o Talker)")]  # fmt: skip
    picked = qa.QueryPlan(
        entities=["PaperTalker"], hypothetical_answer="", question_type="ablation",
        models=["PaperTalker", "PaperTalker (w/o Par.)"], metrics=["accuracy"], settings=["cursor ablation"],
        ablation={"full": "PaperTalker", "ablated": "PaperTalker (w/o Par.)"},
    )  # fmt: skip

    def plan(question):
        llm = StubLLM({"QueryPlan": picked.model_copy(deep=True)})
        return engine(llm, driver=neo4j_mock(lambda q, p: rows if _vocabulary_read(q) else [])[0]).plan_query(question)

    cursor = plan("How much does the cursor improve localization accuracy in the cursor ablation?")
    assert cursor.models == ["PaperTalker"] and cursor.metrics == ["accuracy"]
    assert (cursor.ablation.full, cursor.ablation.ablated) == ("PaperTalker", "")
    parallel = plan("How much faster does parallel talking-head generation make PaperTalker?")
    assert parallel.models == ["PaperTalker", "PaperTalker (w/o Par.)"]  # "Par." is the question's "parallel"
    assert parallel.ablation.ablated == "PaperTalker (w/o Par.)"


def test_citation_parsing_knows_r_labels():
    assert qa.normalise_citations("A 【R2†L1】.") == "A [R2]."
    assert qa.cited_claims("FooNet wins on MMLU [R1, 2][C3].") == [("FooNet wins on MMLU.", ["R1", "R2", "C3"])]
    assert qa.render_citations("A [R1].", {"R1": ["chunk_00040", "chunk_00052"]}) == (
        "A [Ref: chunk_00040] [Ref: chunk_00052]."
    )


# ─────────────────────────────────────────────
# Multi-part questions: one passage per part
# ─────────────────────────────────────────────
def test_the_plan_keeps_at_most_three_distinct_sub_questions():
    plan = qa.QueryPlan.model_validate(
        {"entities": [], "hypothetical_answer": "h", "sub_questions": ["a?", " a? ", "", 3, "b?", "c?", "d?"]}
    )
    assert plan.sub_questions == ["a?", "b?", "c?"]
    assert qa.QueryPlan.model_validate({"entities": [], "hypothetical_answer": "h"}).sub_questions == []
    assert qa.QueryPlan.model_validate(
        {"entities": [], "hypothetical_answer": "h", "sub_questions": "x?"}
    ).sub_questions == ["x?"]


def test_cover_parts_adds_the_best_passage_of_a_part_the_ranked_set_missed():
    # vit-core-04: the reranked set is all Table 2; the fine-tuning resolution sits in Section 4.1
    table = [hit(f"t{i}", f"Table 2 ImageNet accuracy 88.55 row {i}", 1.0) for i in range(3)]
    setup = hit("s41", "ViT-H/14 was fine-tuned at resolution 518", 0.9)
    other = hit("x", "unrelated text", 0.8)
    per_part = iter([[*table, other], [other, setup, table[0]]])  # each part's own vector hits
    calls = []
    eng = engine(StubLLM({}), reranker=FakeReranker())
    eng.vector_search_with_vector = lambda vec, top_k=20: calls.append(top_k) or [dict(h) for h in next(per_part)]
    eng._retrieval_trace = {}
    parts = ["Which model reaches 88.55 ImageNet accuracy?", "At what resolution was ViT-H/14 fine-tuned?"]
    out = eng.cover_parts(parts, [dict(h) for h in table], qa.QAConfig())
    assert [c["id"] for c in out] == ["t0", "t1", "t2", "s41"]  # part 1 already covered; part 2 adds s41
    assert eng._retrieval_trace == {"sub_questions": parts, "part_chunks": {"s41": parts[1]}}
    assert calls == [qa.SUB_QUESTION_FETCH, qa.SUB_QUESTION_FETCH]


def test_cover_parts_skips_figures_when_figure_chunks_are_off_and_adds_nothing_already_there():
    fig = hit("f1", "figure of the speed-up", 1.0, ctype="picture")
    txt = hit("c1", "the speed-up is 6x", 0.5)
    eng = engine(StubLLM({}), hits={"all": [fig, txt]})
    cfg = qa.QAConfig(figure_chunks=False)
    assert [c["id"] for c in eng.cover_parts(["speed-up?", "why?"], [dict(txt)], cfg)] == ["c1"]
    assert [c["id"] for c in eng.cover_parts(["speed-up?", "why?"], [], qa.QAConfig())] == ["f1"]


def test_cover_parts_finds_a_part_by_its_words_when_vector_search_misses_it():
    # vit-core-04: "518 for ViT-H/14" sits in a paragraph on optimisers, 26th by vector, 3rd by BM25
    table = [hit(f"t{i}", f"Table 2 ImageNet accuracy row {i}", 1.0) for i in range(3)]
    paper = [
        {
            "id": "p1",
            "text": "We fine-tune ViT-H/14 at resolution 518 with SGD",
            "section": "4.1",
            "page": 5,
            "type": "text",
        },
        {"id": "p2", "text": "Adam is used for pre-training", "section": "4.1", "page": 5, "type": "text"},
    ]
    eng = engine(StubLLM({}), reranker=FakeReranker({"resolution 518": 0.9}))
    eng.vector_search_with_vector = lambda vec, top_k=20: [dict(h) for h in table]
    eng.paper_chunks = lambda: [dict(c) for c in paper]
    parts = ["At what resolution was ViT-H/14 fine-tuned?"]
    assert [c["id"] for c in eng.cover_parts(parts, [dict(h) for h in table], qa.QAConfig())] == [
        "t0",
        "t1",
        "t2",
        "p1",
    ]


def test_cover_parts_adds_a_lower_ranked_passage_only_when_it_scores_well():
    present = hit("a", "the timeout is 30 s for mini-swe-agent", 1.0)
    weak = hit("b", "unrelated words", 0.9)
    eng = engine(StubLLM({}), hits={"all": [present, weak]}, reranker=FakeReranker({"timeout": 0.95, "unrelated": 0.1}))
    eng.paper_chunks = lambda: []
    out = eng.cover_parts(["what timeout?"], [dict(present)], qa.QAConfig())
    assert [c["id"] for c in out] == ["a"]  # the best is there; the next scores below PART_MIN_SCORE
    strong = FakeReranker({"timeout": 0.95, "unrelated": qa.PART_MIN_SCORE})
    eng.reranker = strong
    assert [c["id"] for c in eng.cover_parts(["what timeout?"], [dict(present)], qa.QAConfig())] == ["a", "b"]


def test_paper_chunks_reads_every_chunk_and_is_empty_without_neo4j():
    driver, _ = neo4j_mock(lambda q, params: [{"id": "c1", "text": "t", "section": "s", "page": 1, "type": "text"}])
    assert [c["id"] for c in engine(StubLLM({}), driver=driver).paper_chunks()] == ["c1"]
    assert engine(StubLLM({})).paper_chunks() == []
    broken, session = neo4j_mock(lambda q, params: [])
    session.run.side_effect = RuntimeError("down")
    assert engine(StubLLM({}), driver=broken).paper_chunks() == []


def test_the_plan_takes_rows_to_exclude_and_coerces_them_like_slots():
    plan = qa.QueryPlan.model_validate({"entities": [], "hypothetical_answer": "h", "exclude": "Ensemble"})
    assert plan.exclude == ["Ensemble"]
    assert qa.QueryPlan.model_validate({"entities": [], "hypothetical_answer": "h"}).exclude == []
    assert "exclude:" in qa.PLAN_PROMPT and "never guess its name" in qa.PLAN_PROMPT


def test_computed_values_admit_every_difference_a_computed_line_states():
    from qa_routes import ResultFact

    fact = ResultFact("lead", "x", [], {"differences": [7.5, -4.0], "difference": 1.1, "reverse_relative": 179.7})
    values = qa.computed_values(fact)
    assert {Decimal("7.5"), Decimal("4.0"), Decimal("1.1"), Decimal("179.7")} <= values
    assert qa.computed_values(ResultFact("lead", "x", [], {"differences": [True, "7"]})) == set()


def test_a_table_the_question_names_adds_its_best_passages(monkeypatch):
    engine = qa.QAEngine.__new__(qa.QAEngine)
    engine.reranker = None
    table = [{"id": f"chunk_0006{i}", "text": f"Table 6: rows {i}", "section": "5", "page": 9, "type": "table"}
             for i in range(3)]  # fmt: skip
    engine.driver, session = neo4j_mock(lambda q, params: table if params.get("prefix") == "Table 6:" else [])
    have = [{"id": "chunk_00001", "text": "t", "score": 0.9}]
    out = engine.named_table_chunks(["Table 6"], "Among the studies in Table 6 ...", have)
    assert [c["id"] for c in out] == ["chunk_00001", "chunk_00060", "chunk_00061"]
    assert [params["prefix"] for _, params in cypher_calls(session)] == ["Table 6:"]
    assert engine.named_table_chunks([], "q", have) == have
    assert engine.named_table_chunks(["Table 6"], "q", [*have, table[0]])[-1]["id"] == "chunk_00061"


def test_cover_parts_passes_over_lexical_hits_the_context_already_holds():
    # vit-core-04: Tables 5 and 6 (in the context) took two of three lexical slots; the 518 passage was 4th
    held = [
        hit(f"t{i}", f"At what resolution was ViT-H/14 fine-tuned? resolution 384, table {i}", 1.0) for i in range(3)
    ]
    paper = [{**h, "score": 0.0} for h in held] + [
        {
            "id": "p20",
            "text": "higher: 518 for ViT-H/14",
            "section": "4.1",
            "page": 5,
            "type": "text",
        }
    ]
    eng = engine(StubLLM({}), reranker=FakeReranker({"518": 0.9, "384": 0.95}))
    eng.vector_search_with_vector = lambda vec, top_k=20: [dict(h) for h in held]
    eng.paper_chunks = lambda: [dict(c) for c in paper]
    out = eng.cover_parts(["At what resolution was ViT-H/14 fine-tuned?"], [dict(h) for h in held], qa.QAConfig())
    assert [c["id"] for c in out] == ["t0", "t1", "t2", "p20"]
