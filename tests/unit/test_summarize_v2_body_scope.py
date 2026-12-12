"""Whole-body evidence and fact-source admission (docs/design/fact_inventory.md, 2026-11-16): with
`V2_EVIDENCE_SCOPE=body` a field reads every body passage when the body fits the allocation, and the passages
its inventory facts come from are admitted first. Fakes only: no model, no Neo4j."""

from __future__ import annotations

import json
import sys

import pytest

import fact_inventory as fi
import fact_plan as fp
import summarize_v2 as sv2
from summary_policy import BODY_RESERVE_TOKENS, evidence_policy
from tests.fixtures.fakes import FakeModels, StubLLM
from tests.unit.test_summarize_v2_retrieval import corpus_of, rec

GEMINI = ["gemini:gemini-3.5-flash-lite"]
WORDS = ("gate", "key", "pool", "sigmoid", "weight", "layer", "width", "depth", "corpus", "split", "metric", "score")


def paper() -> list[sv2.ChunkRec]:
    """30 body passages in four sections, 2 appendix passages, a reference list and a figure description."""
    roles = ["introduction"] * 4 + ["other"] * 10 + ["experiments"] * 8 + ["results"] * 8

    def text(i: int, about: str) -> str:  # mostly its own words: overlapping windows are near-duplicates
        return f"The {about} passage reports " + " ".join(f"{w}{i}" for w in WORDS) + " results."

    body = [rec(i, text(i, role), role=role, section=f"{role.title()}") for i, role in enumerate(roles)]
    extra = [
        rec(30, text(30, "appendix"), role="appendix", section="A Extra"),
        rec(31, text(31, "appendix"), role="appendix", section="B Proofs"),
        rec(32, "[1] A cited paper. 2019.", role="references", section="References"),
        rec(33, "[RESULT_CHART] A bar chart.", ctype="picture", section="Results"),
    ]
    return body + extra


# ── The policy ───────────────────────────────────────────────────────────
def test_the_scope_is_ranked_unless_asked(monkeypatch):
    policy = evidence_policy(GEMINI)
    assert policy.scope == "ranked" and policy.body_chars == 0 and policy.total_tokens == 32000
    monkeypatch.setenv("V2_EVIDENCE_SCOPE", "body")
    policy = evidence_policy(GEMINI)
    assert policy.scope == "body" and policy.total_tokens == 48000
    assert policy.body_chars == (48000 - BODY_RESERVE_TOKENS) * 2
    monkeypatch.setenv("V2_SUMMARY_PROMPT_TOKENS", "64000")
    assert evidence_policy(GEMINI).body_chars == (64000 - BODY_RESERVE_TOKENS) * 2
    # a chain with a small-context model keeps the legacy budgets and the ranked scope
    assert evidence_policy([*GEMINI, "groq:qwen/qwen3.8-27b"]).scope == "ranked"


def test_a_body_scope_the_chain_cannot_use_is_reported(monkeypatch, caplog):
    monkeypatch.setenv("V2_EVIDENCE_SCOPE", "body")
    with caplog.at_level("WARNING", logger="summary_policy"):
        assert evidence_policy(["groq:qwen/qwen3.8-27b"]).scope == "ranked"
    assert "V2_EVIDENCE_SCOPE=body" in caplog.text
    caplog.clear()
    with caplog.at_level("WARNING", logger="summary_policy"):
        assert evidence_policy(GEMINI).scope == "body"
    assert caplog.text == ""


def test_an_unknown_scope_is_an_error(monkeypatch):
    monkeypatch.setenv("V2_EVIDENCE_SCOPE", "everything")
    with pytest.raises(ValueError, match="V2_EVIDENCE_SCOPE"):
        evidence_policy(GEMINI)


# ── Retrieval ────────────────────────────────────────────────────────────
def test_a_field_reads_the_whole_body_when_it_fits(monkeypatch):
    monkeypatch.setenv("V2_EVIDENCE_SCOPE", "body")
    chunks = paper()
    trace: list[dict] = []
    chosen = sv2.retrieve(
        "results", "What are the results?", corpus_of(chunks), FakeModels(), trace, policy=evidence_policy(GEMINI)
    )
    ids = [c["id"] for c in chosen]
    body = [f"c{i}" for i in range(30)]
    assert [i for i in ids if i in body] == body  # every body passage, in document order
    assert set(ids) - set(body) <= {"c30", "c31"} and "c32" not in ids and "c33" not in ids
    status = {t["id"]: t for t in trace}
    assert all(status[i]["status"] == "chosen" for i in body)
    assert any(t["admitted_by"] == "body" for t in trace)  # passages the ranking never reached
    assert all(isinstance(c["rerank_score"], float) for c in chosen)


def test_a_body_too_large_for_the_allocation_is_ranked_as_before(monkeypatch):
    chunks = paper()
    ranked = sv2.retrieve(
        "results", "What are the results?", corpus_of(chunks), FakeModels(), policy=evidence_policy(GEMINI)
    )
    monkeypatch.setenv("V2_EVIDENCE_SCOPE", "body")
    monkeypatch.setenv("V2_SUMMARY_PROMPT_TOKENS", str(BODY_RESERVE_TOKENS + 500))  # room for 1,000 characters
    policy = evidence_policy(GEMINI)
    assert policy.body_chars < sum(len(c.text) for c in chunks[:30])
    small = sv2.retrieve("results", "What are the results?", corpus_of(chunks), FakeModels(), policy=policy)
    assert len(small) < 30 and {c["id"] for c in small} <= {c["id"] for c in ranked} | {"c30", "c31"}


def test_the_passages_of_a_fields_facts_are_admitted_first():
    chunks = paper()
    policy = evidence_policy(GEMINI)
    plain = {
        c["id"]
        for c in sv2.retrieve("results", "What are the results?", corpus_of(chunks), FakeModels(), policy=policy)
    }
    assert "c31" not in plain  # an appendix proof: never ranked in
    trace: list[dict] = []
    chosen = sv2.retrieve(
        "results",
        "What are the results?",
        corpus_of(chunks),
        FakeModels(),
        trace,
        policy=policy,
        required=["c31", "c32", "missing"],
    )
    assert "c31" in {c["id"] for c in chosen} and "c32" not in {c["id"] for c in chosen}  # never a reference list
    entry = next(t for t in trace if t["id"] == "c31")
    assert entry["reserved_for"] == "fact" and entry["status"] == "chosen"


def test_fact_sources_take_at_most_half_the_passages():
    chunks = paper()
    policy = evidence_policy(GEMINI)
    trace: list[dict] = []
    sv2.retrieve(
        "results",
        "What are the results?",
        corpus_of(chunks),
        FakeModels(),
        trace,
        policy=policy,
        required=[f"c{i}" for i in range(4, 30)],  # more than half of the 28 passages
    )
    assert sum(t["reserved_for"] == "fact" for t in trace) == policy.max_chunks // 2


def test_an_appendix_fact_source_joins_the_whole_body(monkeypatch):
    monkeypatch.setenv("V2_EVIDENCE_SCOPE", "body")
    chosen = sv2.retrieve(
        "results",
        "What are the results?",
        corpus_of(paper()),
        FakeModels(),
        policy=evidence_policy(GEMINI),
        required=["c31"],
    )
    assert {f"c{i}" for i in range(30)} | {"c31"} <= {c["id"] for c in chosen}


# ── main(): the inventory reaches the writer and the debug file ──────────
GRAPH = {
    "title": "Zephyr",
    "chunks": [
        {
            "id": "c0",
            "order": 0,
            "text": "We present Zephyr, a gated encoder for long documents.",
            "section": "Abstract",
            "role": "abstract",
            "type": "text",
            "pages": [1],
        },
        {
            "id": "c1",
            "order": 1,
            "text": "We train with Adam for 100,000 steps on the Orbit corpus of 1.2M documents.",
            "section": "4 Experiments",
            "role": "experiments",
            "type": "text",
            "pages": [5],
        },
        {
            "id": "c2",
            "order": 2,
            "text": "Without the gate, Zephyr-L drops to 87.2 F1 on Orbit.",
            "section": "A Extra",
            "role": "appendix",
            "type": "text",
            "pages": [11],
        },
    ],
}


def test_main_extracts_the_inventory_once_and_plans_the_field_from_it(monkeypatch, tmp_path):
    monkeypatch.delenv(fi.MODE_ENV, raising=False)  # the default is on (2026-11-24)
    monkeypatch.setenv(fi.CACHE_ENV, str(tmp_path / "cache"))
    monkeypatch.setattr(sv2, "Models", lambda use_rerank=True: FakeModels())
    facts = fi.ExtractedFacts(
        facts=[
            fi.ExtractedFact(
                text="Zephyr is trained with Adam for 100,000 steps on the Orbit corpus of 1.2M documents.",
                source="c1",
                fields=["training"],
                importance=1,
            ),
            fi.ExtractedFact(text="Zephyr is trained for 900,000 steps.", source="c1", fields=["training"]),
        ]
    )
    llms = {}

    def make(purpose):
        llms[purpose] = StubLLM(
            {
                "ExtractedFacts": facts,
                "RowVerdicts": sv2.RowVerdicts(verdicts=[]),
                "text": "Zephyr is trained with Adam for 100,000 steps on the Orbit corpus of 1.2M documents [E2].",
            }
        )
        return llms[purpose]

    monkeypatch.setattr(sv2, "LLM", make)
    graph, out, dbg = tmp_path / "g.json", tmp_path / "s.md", tmp_path / "d.json"
    graph.write_text(json.dumps(GRAPH))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "summarize_v2.py",
            "--saved-graph",
            str(graph),
            "--output",
            str(out),
            "--debug-output",
            str(dbg),
            "--no-graph",
            "--field",
            "training",
        ],
    )
    sv2.main()
    debug = json.loads(dbg.read_text())
    inv = debug["fact_inventory"]
    assert inv["version"] == fi.PROMPT_VERSION and inv["calls"] == 1
    assert [f["chunk_id"] for f in inv["facts"]] == ["c1"] and inv["rejected"][0]["reason"].startswith("number")
    ctx = debug["field_contexts"]["training"]
    assert [f["requirement"] for f in ctx["fact_plan"]] == [fp.PAPER_FACT]
    assert ctx["fact_coverage"]["required"]["kept"] == ["F1"]
    calls = llms["summarize"].calls
    assert calls[0]["key"] == "ExtractedFacts"  # the inventory comes before any field
    assert calls[0]["keep"] == 1  # the one planned field call keeps its attempt (--field: no synthesis)
    assert "FACT PLAN" in calls[1]["prompt"] and "100,000 steps on the Orbit corpus" in calls[1]["prompt"]


def test_main_with_the_switch_off_makes_no_inventory_call(monkeypatch, tmp_path):
    monkeypatch.setenv(fi.MODE_ENV, "off")
    monkeypatch.setattr(sv2, "Models", lambda use_rerank=True: FakeModels())
    llm = StubLLM({"text": "Zephyr is trained with Adam [E2].", "RowVerdicts": sv2.RowVerdicts(verdicts=[])})
    monkeypatch.setattr(sv2, "LLM", lambda purpose: llm)
    graph, dbg = tmp_path / "g.json", tmp_path / "d.json"
    graph.write_text(json.dumps(GRAPH))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "summarize_v2.py",
            "--saved-graph",
            str(graph),
            "--output",
            str(tmp_path / "s.md"),
            "--debug-output",
            str(dbg),
            "--no-graph",
            "--field",
            "training",
        ],
    )
    sv2.main()
    assert all(c["key"] != "ExtractedFacts" for c in llm.calls)
    assert json.loads(dbg.read_text())["fact_inventory"] is None
