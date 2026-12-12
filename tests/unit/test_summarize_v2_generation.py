"""
summarize_v2 generation (stage 3) with the LLM stubbed: evidence/prompt assembly and
citation markers, the number-grounding repair, the row check, synthesis, error handling,
and main() end to end on a mocked graph.
"""

from __future__ import annotations

import json
import sys

import pytest

import summarize_v2 as sv2
from doc_utils import UNVERIFIED_MARK
from llm_client import LLMResult, LLMUnavailable
from tests.fixtures.fakes import FakeModels, StubLLM, neo4j_mock

CHUNKS = [
    {
        "id": "chunk_00001",
        "text": "FooNet reaches 97.3% precision on Fox.",
        "section": "4 Results",
        "page": "p.5",
        "type": "text",
    },
    {
        "id": "chunk_00002",
        "text": "Table 2: x\nColumns: Model | P\nFooNet — P: 97.3",
        "section": "4 Results",
        "page": "p.6",
        "type": "table",
    },
]
FIGS = [
    {"id": "chunk_00009", "text": "[RESULT_CHART] Bars.", "section": "4 Results", "page": "p.7", "type": "RESULT_CHART"}
]
FACTS = ["FooNet — precision on Fox: 97.3% (p.5)"]


# ─────────────────────────────────────────────
# Evidence (prompt context) assembly
# ─────────────────────────────────────────────
def test_build_evidence_orders_chunks_then_figures_then_graph_facts():
    ev, ids = sv2.build_evidence(CHUNKS, FIGS, FACTS)
    blocks = ev.split("\n\n")
    assert blocks[0] == "[E1] (4 Results, p.5) FooNet reaches 97.3% precision on Fox."
    assert blocks[1].startswith("[E2] table (4 Results, p.6) Table 2: x")
    assert blocks[-2] == "[E3] figure (4 Results, p.7) [RESULT_CHART] Bars."
    assert blocks[-1] == "[G1] FooNet — precision on Fox: 97.3% (p.5)"
    assert ids == {"E1": "chunk_00001", "E2": "chunk_00002", "E3": "chunk_00009", "G1": []}  # plain str: no sources


def test_build_evidence_maps_graph_facts_to_their_source_chunks():
    fact = sv2.GraphFact("FooNet — precision on Fox: 97.3% (p.5)", ["chunk_00012", "chunk_00003", "chunk_00012"])
    ev, ids = sv2.build_evidence([], [], [fact])
    assert ev == "[G1] FooNet — precision on Fox: 97.3% (p.5)"
    assert ids == {"G1": ["chunk_00003", "chunk_00012"]}  # deduplicated, document order


def test_debug_figures_are_the_full_text_that_went_into_the_evidence_block():
    long_fig = {**FIGS[0], "text": "[RESULT_CHART] " + "Bars rise with scale. " * 100}  # ~2.1K chars, far over 200
    ctx = sv2.figure_context([long_fig, FIGS[0]])
    ev, _ = sv2.build_evidence(CHUNKS, [long_fig, FIGS[0]], [])
    blocks = ev.split("\n\n")
    figure_blocks = [b for b in blocks if " figure (" in b.split("\n")[0]]
    assert len(ctx["figures"]) == len(figure_blocks) == 2
    for text, block in zip(ctx["figures"], figure_blocks, strict=True):
        assert block.endswith(") " + text)  # the evidence block holds exactly this string
    assert len(ctx["figures"][0]) == len(long_fig["text"]) > 200
    assert all(isinstance(f, str) for f in ctx["figures"])  # consumers still get a list of strings
    assert ctx["figure_refs"][1] == {"id": "chunk_00009", "page": "p.7", "section": "4 Results", "type": "RESULT_CHART"}
    assert sv2.figure_context([]) == {"figures": [], "figure_refs": []}


def test_build_evidence_of_nothing_is_empty():
    assert sv2.build_evidence([], [], []) == ("", {})


def test_build_evidence_omits_missing_meta():
    ev, _ = sv2.build_evidence([{"id": "c", "text": "t", "section": "", "page": ""}], [], [])
    assert ev == "[E1] () t"


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("Fine【E1】 and 【E2†L3】.", "Fine[E1] and [E2]."),
        ("【G3】 graph", "[G3] graph"),
        ("  plain  ", "plain"),
        (None, ""),
    ],
)
def test_normalise_citations(raw, clean):
    assert sv2._normalise_citations(raw) == clean


@pytest.mark.parametrize(
    ("text", "stripped"),
    [
        ("It works [E1][G2]. Done [E3].", "It works. Done."),
        ("Mixed [E1, E2] and [E3,G4].", "Mixed and."),
        ("No markers.", "No markers."),
    ],
)
def test_citation_markers_are_stripped_for_the_final_markdown(text, stripped):
    assert sv2._CITE.sub("", text) == stripped


# ─────────────────────────────────────────────
# Number grounding
# ─────────────────────────────────────────────
@pytest.mark.parametrize(
    ("answer", "evidence", "bad"),
    [
        ("FooNet gets 97.30% [E1].", "97.3%", []),  # trailing zero
        ("It costs 1,200 tokens.", "1200 tokens", []),  # thousands separator
        ("FooNet gets 98.2% using 3 stages.", "97.3%", ["98.2"]),  # small integers ignored
        ("Released in 2024.", "nothing", ["2024"]),  # years are checked
        ("12 layers and 13 heads.", "nothing", ["13"]),  # ≤ 12 ignored, 13 not
        ("See [E12] for 0.5.", "0.5", []),  # citation ids are not numbers
        ("Gundam-M uses 1\u202f853 tokens.", "Gundam-M 1853", []),  # FYP-130: narrow no-break space
        ("Gundam-M uses 1 853 tokens.", "Gundam-M 1853", []),  # plain space, three digits follow
        ("Gundam-M uses 1,853 tokens.", "Gundam-M 1853", []),
        ("Gundam-M uses 1853 tokens.", "Gundam-M 1\u202f853", []),  # the corpus side too
        ("Gundam-M uses 1\u202f853 tokens.", "853 tokens", ["1853"]),  # one number, not 1 and 853
        ("Gundam-M uses 1 853 tokens.", "nothing", ["853"]),  # a plain space never joins a flagged number
        ("Modes use 64 256 tokens.", "64 or 256", []),  # a plain space between two numbers
        ("Table 3 100 tokens.", "100 tokens", []),  # a small integer next to a number
        ("Uses 64 [E3] 999 tokens.", "64 only", ["999"]),  # a citation between two numbers
        ("Cell reads 100.", "Tiny 100 256", []),  # a merged cell still holds both numbers
        # The evidence keeps a sign, the answer is read without one: compared as magnitudes (Freehand).
        ("ALE drops by -3.8 pp (CI -7.6 to -0.5).", "ALE (-3.8 pp, 95% CI [-7.6, -0.5])", []),
        ("Accuracy falls by 3.8 pp.", "ALE (-3.8 pp)", []),
        ("Cost falls 30%-74% across settings.", "by 49% (30%-74% across settings)", []),  # a range's end
        ("The prefix shrinks by 93% to 98%.", "(∼0.35K in Freehand, -93% to -98%)", []),
        ("The prefix shrinks by 94%.", "(-93% to -98%)", ["94"]),  # the magnitude must still match
        ("A gain of 3.8 pp.", "−3.8 pp", []),  # a Unicode minus
    ],
)
def test_unsupported_numbers(answer, evidence, bad):
    assert sv2.unsupported_numbers(answer, evidence) == bad


def test_answer_field_without_evidence_does_not_call_the_llm():
    llm = StubLLM({})
    answer, info = sv2.answer_field("results", "q", "t", "p", "   ", llm, verify=True)
    assert answer == "Insufficient context to answer this question." and llm.calls == []
    assert info == {"unsupported": []}


def test_answer_field_prompt_contains_title_primary_question_and_evidence():
    ev, _ = sv2.build_evidence(CHUNKS, [], FACTS)
    llm = StubLLM({"text": "FooNet reaches 97.3% [E1]."})
    answer, info = sv2.answer_field("abstract", "What are the results?", "FooNet paper", "FooNet", ev, llm, verify=True)
    call = llm.calls[0]
    assert call["system"] == sv2.field_system("abstract") and call["max_tokens"] == sv2.FIELD_MAX_TOKENS
    assert call["system"] != sv2.FIELD_SYSTEM  # plan/1 rewords the absence rule (test_summarize_v2_absence)
    assert call["prompt"] == (
        "Paper: FooNet paper\nLikely main model/system (auto-detected): FooNet\n"
        f"Question: What are the results?\n\nEVIDENCE\n{ev}"
    )
    assert answer == "FooNet reaches 97.3% [E1]." and info["citations"] == ["E1"]
    assert info["unsupported"] == [] and info["repaired"] is False and info["model"] == "stub:model"


def test_answer_field_names_a_proposed_method_that_is_not_the_primary_model():
    # A method paper whose results are reported on another model: told only "main model: GPT-9", the
    # writer answered "the excerpts do not cover the core idea" for the method's own passages (lora run).
    llm = StubLLM({"text": "FooLA adds low-rank updates [E1]."})
    sv2.answer_field("approach", "q", "FooLA: paper", "GPT-9", "[E1] x", llm, verify=False, proposed="FooLA")
    assert llm.calls[0]["prompt"].startswith(
        "Paper: FooLA: paper\nProposed method/system (named in the title): FooLA\n"
        "Main model in the reported results (auto-detected): GPT-9\nQuestion: q"
    )


def test_answer_field_prompt_is_unchanged_when_the_proposed_method_is_the_primary():
    for proposed in ("", "foonet"):
        llm = StubLLM({"text": "ok"})
        sv2.answer_field("results", "q", "FooNet: paper", "FooNet", "[E1] x", llm, verify=False, proposed=proposed)
        assert llm.calls[0]["prompt"].startswith(
            "Paper: FooNet: paper\nLikely main model/system (auto-detected): FooNet\nQuestion: q"
        )


@pytest.mark.parametrize(
    "answer, refuses",
    [
        ("The excerpts do not cover the main claimed contributions of the paper.", True),  # lora run
        ("The provided excerpts do not cover any training procedure [E2].", True),  # paper2video run
        ("The excerpts do not cover a specific final takeaway beyond the conclusion, but X [E1].", True),
        ("The provided excerpts do not mention any stated limitations regarding LoRA.", True),
        ("The evidence does not provide the core idea.", True),
        ("FooNet reaches 97.3% [E1]. The excerpts do not cover its training.", False),  # not the opening
        ("The paper does not use pre-training; FooNet learns from scratch [E1].", False),  # a finding
        ("Excerpts from three benchmarks show gains [E1].", False),
        ("", False),
    ],
)
def test_opens_with_refusal(answer, refuses):
    assert sv2.opens_with_refusal(answer) is refuses


def test_answer_field_retries_an_answer_that_opens_with_a_refusal():
    # lora run: "The excerpts do not cover the main claimed contributions" with the conclusion in evidence.
    llm = StubLLM({"text": ["The excerpts do not cover the contributions.", "FooNet adds low-rank updates [E1]."]})
    answer, info = sv2.answer_field("contributions", "q", "t", "p", "[E1] low-rank 97.3", llm, verify=True, reserve=3)
    assert answer == "FooNet adds low-rank updates [E1]." and info["refusal_repair"] == {"accepted": True}
    retry = llm.calls[1]
    assert "YOUR PREVIOUS ANSWER:\nThe excerpts do not cover the contributions." in retry["prompt"]
    assert "Do not open with what the excerpts lack" in retry["prompt"] and retry["keep"] == 3
    assert [d["call"] for d in info["drafts"]] == ["initial", "refusal_repair"]


def test_refusal_repair_keeps_the_first_answer_when_the_retry_still_refuses():
    llm = StubLLM({"text": ["The excerpts do not cover training [E1].", "The excerpts do not cover it either."]})
    answer, info = sv2.answer_field("implications", "q", "t", "p", "[E1] x", llm, verify=True)
    assert answer == "The excerpts do not cover training [E1]." and len(llm.calls) == 2
    assert info["refusal_repair"] == {"accepted": False, "reason": "still refuses"}
    assert info["drafts"][-1]["accepted"] is False


def test_refusal_repair_rejects_a_retry_with_more_unsupported_numbers():
    llm = StubLLM({"text": ["The excerpts do not cover results.", "FooNet reaches 99.9% [E1]."]})
    answer, info = sv2.answer_field("implications", "q", "t", "p", "[E1] 97.3", llm, verify=True)
    assert answer == "The excerpts do not cover results." and len(llm.calls) == 2
    assert info["refusal_repair"] == {"accepted": False, "reason": "unsupported numbers"}


def test_refusal_repair_failure_keeps_the_first_answer():
    llm = StubLLM({"text": ["The excerpts do not cover results.", LLMUnavailable("quota")]})
    answer, info = sv2.answer_field("implications", "q", "t", "p", "[E1] x", llm, verify=True)
    assert answer == "The excerpts do not cover results." and info["refusal_repair"]["accepted"] is False


def test_answer_field_unknown_title_and_primary_are_spelled_out():
    llm = StubLLM({"text": "ok"})
    sv2.answer_field("results", "q", "", "", "[E1] x", llm, verify=False)
    assert "Paper: unknown\nLikely main model/system (auto-detected): unknown" in llm.calls[0]["prompt"]


def test_answer_field_repairs_numbers_missing_from_the_evidence():
    ev, _ = sv2.build_evidence(CHUNKS, [], [])
    llm = StubLLM({"text": ["FooNet reaches 99.9% [E1].", "FooNet reaches 97.3% [E1]."]})
    answer, info = sv2.answer_field("results", "q", "t", "p", ev, llm, verify=True)
    assert answer == "FooNet reaches 97.3% [E1]." and info["repaired"] and info["unsupported"] == []
    repair_prompt = llm.calls[1]["prompt"]
    assert "YOUR PREVIOUS ANSWER:\nFooNet reaches 99.9% [E1]." in repair_prompt
    assert "do not appear in the evidence: 99.9" in repair_prompt


def test_answer_field_without_verify_never_repairs():
    llm = StubLLM({"text": "FooNet reaches 99.9% [E1]."})
    _, info = sv2.answer_field("results", "q", "t", "p", "[E1] 97.3", llm, verify=False)
    assert len(llm.calls) == 1 and info["unsupported"] == []


def test_answer_field_reports_llm_unavailable_instead_of_raising():
    llm = StubLLM({"text": LLMUnavailable("all models exhausted")})
    answer, info = sv2.answer_field("results", "q", "t", "p", "[E1] x", llm, verify=True)
    assert answer == "Error: could not generate answer." and "exhausted" in info["error"]


def test_failed_repair_keeps_the_first_answer():
    llm = StubLLM({"text": ["Score 99.9 [E1].", LLMUnavailable("quota")]})
    answer, info = sv2.answer_field("results", "q", "t", "p", "[E1] 97.3", llm, verify=True)
    # the number survives the failed repair: kept, with the marker right after it
    assert answer == f"Score 99.9{UNVERIFIED_MARK} [E1]." and info["unsupported"] == ["99.9"] and not info["repaired"]


def test_gpt_oss_fullwidth_citations_are_normalised_in_answers():
    llm = StubLLM({"text": "Score 97.3【E1†L2】."})
    answer, info = sv2.answer_field("results", "q", "t", "p", "[E1] 97.3", llm, verify=True)
    assert answer == "Score 97.3[E1]." and info["citations"] == ["E1"]


# ─────────────────────────────────────────────
# Row check helpers
# ─────────────────────────────────────────────
@pytest.mark.parametrize(
    ("clause", "a", "b", "contrasted"),
    [
        ("ranges from 64 to 400 tokens", "64", "400", True),
        ("uses 100 instead of 256", "100", "256", True),
        ("between 1200-1300 tokens", "1200", "1300", True),
        ("with 100 tokens yields 0.138", "100", "0.138", False),
        ("only 5 here", "5", "7", False),  # a number missing → False
    ],
)
def test_contrasted(clause, a, b, contrasted):
    assert sv2._contrasted(clause, a, b) is contrasted


@pytest.mark.parametrize(
    ("clause", "labels", "named"),
    [
        ("the Large mode reaches 0.138", {"Large (group: DeepSeek-OCR)"}, True),
        ("OCRFlux‑3B needs 3949 tokens", {"OCRFlux-3B"}, True),  # non-breaking hyphen
        ("Marker [1] is slow", {"Marker [1]"}, True),
        ("with 100 tokens", {"Small"}, False),
    ],
)
def test_names_row(clause, labels, named):
    assert sv2._names_row(clause, labels) is named


def test_sentence_numbers_join_thin_gaps_but_not_plain_spaces():
    assert sv2._sentence_numbers("Gundam-M uses 1\u202f853 tokens; Table 3 100 tokens yield 0.138.") == [
        "1853",
        "100",
        "0.138",
    ]


def test_sentence_numbers_skip_small_integers_and_years():
    assert sv2._sentence_numbers("In 2024 we used 3 GPUs, 640 images and 0.5 dropout.") == ["640", "0.5"]


def test_row_check_without_table_numbers_checks_nothing():
    checker = StubLLM({})
    assert sv2.row_check("FooNet is good [E1].", "[E1] (x) prose only", checker) == ([], 0)
    assert checker.calls == []


def test_row_check_survives_an_unavailable_checker():
    view_text = (
        "[E1] table (4 Results, p.9) Table 3: t\nColumns: Model | Tokens | Score\n"
        "Small — Tokens: 100; Score: 0.221\nLarge — Tokens: 400; Score: 0.138"
    )
    checker = StubLLM({"RowVerdicts": LLMUnavailable("quota")})
    bad, n = sv2.row_check("With 100 tokens it yields 0.138 [E1].", view_text, checker)
    assert n == 2 and [b["number"] for b in bad] == ["0.138"]  # deterministic part still applies


def test_evidence_cells_ignore_non_table_blocks():
    assert sv2.evidence_cells("[E1] (Intro) Just prose — with a dash: 5") == []


# ─────────────────────────────────────────────
# Answers cut off at the token limit
# ─────────────────────────────────────────────
def cut(text: str, retried: bool = True) -> LLMResult:
    return LLMResult(text=text, model="gemini:flash", finish_reason="FinishReason.MAX_TOKENS", length_retry=retried)


@pytest.fixture
def progress_warnings(monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(sv2.progress, "warning", seen.append)
    return seen


def test_a_field_answer_still_cut_off_is_recorded_and_warned(progress_warnings):
    llm = StubLLM({"text": cut("FooNet reaches 97.3% [E1] and then the")})
    answer, info = sv2.answer_field("results", "q", "t", "p", "[E1] 97.3", llm, verify=False)
    assert answer.startswith("FooNet reaches 97.3%")
    assert info["truncation"] == {
        "call": "initial",
        "model": "gemini:flash",
        "finish_reason": "FinishReason.MAX_TOKENS",
        "retried": True,
        "truncated": True,
    }
    assert info["drafts"][0]["truncated"] is True
    assert progress_warnings == [
        "results: the model's answer was cut off at its token limit; the field may be incomplete"
    ]


def test_a_cut_off_answer_finished_by_the_retry_is_recorded_without_a_warning(progress_warnings):
    done = LLMResult(text="FooNet reaches 97.3% [E1].", model="gemini:flash", finish_reason="STOP", length_retry=True)
    _, info = sv2.answer_field("results", "q", "t", "p", "[E1] 97.3", StubLLM({"text": done}), verify=False)
    assert info["truncation"]["retried"] and not info["truncation"]["truncated"]
    assert "truncated" not in info["drafts"][0] and progress_warnings == []


def test_a_cut_off_first_answer_replaced_by_a_complete_repair_is_not_flagged(progress_warnings):
    llm = StubLLM({"text": [cut("Score 99.9 [E1] and"), "Score 97.3 [E1]."]})
    answer, info = sv2.answer_field("results", "q", "t", "p", "[E1] 97.3", llm, verify=True)
    assert answer == "Score 97.3 [E1]." and "truncation" not in info
    assert [d.get("truncated", False) for d in info["drafts"]] == [True, False]
    assert not any("cut off" in w for w in progress_warnings)


def test_a_complete_answer_has_no_truncation_record():
    _, info = sv2.answer_field("results", "q", "t", "p", "[E1] 97.3", StubLLM({"text": "97.3 [E1]."}), verify=False)
    assert "truncation" not in info and "truncated" not in info["drafts"][0]


def test_a_cut_off_synthesis_is_recorded_and_warned(progress_warnings):
    trace: dict = {}
    out = sv2.synthesize({"a": "b"}, StubLLM({"text": cut("**Core Claim:** Foo", retried=False)}), truncation=trace)
    assert out == "**Core Claim:** Foo"
    assert trace["call"] == "synthesis" and trace["truncated"] and not trace["retried"]
    assert progress_warnings == [
        "At a Glance: the model's answer was cut off at its token limit; the block may be incomplete"
    ]


# ─────────────────────────────────────────────
# Synthesis
# ─────────────────────────────────────────────
def test_synthesize_sends_the_field_answers_as_json():
    llm = StubLLM({"text": "**Core Claim:** x\n**Key Method:** y\n**Best Result:** 97.3\n**Why It Matters:** z"})
    out = sv2.synthesize({"results": "FooNet reaches 97.3%."}, llm)
    assert out.startswith("**Core Claim:**")
    assert llm.calls[0]["system"] == sv2.SYNTHESIS_SYSTEM and llm.calls[0]["max_tokens"] == sv2.SYNTH_MAX_TOKENS
    assert json.dumps({"results": "FooNet reaches 97.3%."}, indent=2) in llm.calls[0]["prompt"]


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (LLMUnavailable("down"), "Error: synthesis failed."),
        ("   ", "Error: synthesis returned empty."),
    ],
)
def test_synthesize_failures(reply, expected):
    assert sv2.synthesize({"a": "b"}, StubLLM({"text": reply})) == expected


# ─────────────────────────────────────────────
# main(): the whole stage on a mocked graph, stub LLM, fake models
# ─────────────────────────────────────────────
def _graph_rows(q, p):
    if "MATCH (c:Chunk)" in q:
        return [
            {
                "id": "chunk_00000",
                "ord": 0,
                "text": "We present FooNet, which reaches 97.3% precision on Fox.",
                "section": "Abstract",
                "path": "Front Matter",
                "role": "abstract",
                "type": "text",
                "page": 1,
                "pages": [1],
                "ftype": "",
                "emb": None,
            },
            {
                "id": "chunk_00001",
                "ord": 1,
                "text": "In conclusion, FooNet is fast.",
                "section": "7 Conclusion",
                "path": "7 Conclusion",
                "role": "conclusion",
                "type": "text",
                "page": 9,
                "pages": [9],
                "ftype": "",
                "emb": None,
            },
        ]
    if "MATCH (p:Paper)" in q:
        return [{"t": "FooNet: Fast Parsing"}]
    return []


@pytest.fixture
def stage3(monkeypatch, tmp_path):
    import neo4j

    driver, _ = neo4j_mock(_graph_rows)
    monkeypatch.setattr(neo4j.GraphDatabase, "driver", lambda *a, **k: driver)
    monkeypatch.setattr(sv2, "Models", lambda use_rerank=True: FakeModels())
    llms = {}

    def make_llm(purpose):
        llms[purpose] = StubLLM(
            {"text": "FooNet reaches 97.3% precision [E1].", "RowVerdicts": sv2.RowVerdicts(verdicts=[])}
        )
        return llms[purpose]

    monkeypatch.setattr(sv2, "LLM", make_llm)
    # A folder that does not exist yet, like the eval workflow's eval_results/: main creates it.
    out, dbg = tmp_path / "eval_results" / "summary.md", tmp_path / "eval_results" / "debug.json"

    def run(*extra):
        monkeypatch.setattr(
            sys, "argv", ["summarize_v2.py", "--output", str(out), "--debug-output", str(dbg), "--no-graph", *extra]
        )
        sv2.main()
        return out.read_text(), json.loads(dbg.read_text()), llms

    return run


def test_main_single_field_writes_summary_and_debug(stage3):
    md, dbg, llms = stage3("--field", "results")
    assert md == "# Paper Summary — Field Answers\n\n## Results\nFooNet reaches 97.3% precision.\n\n"
    assert dbg["title"] == "FooNet: Fast Parsing" and list(dbg["field_answers"]) == ["results"]
    ctx = dbg["field_contexts"]["results"]
    assert ctx["answer_with_citations"] == "FooNet reaches 97.3% precision [E1]."
    assert ctx["evidence_ids"]["E1"].startswith("chunk_")
    # the funnel: every chunk considered, and the corpus it came from, for offline diagnosis
    assert {c["id"] for c in ctx["candidates"]} <= {c["id"] for c in dbg["corpus_chunks"]}
    assert {c["id"] for c in ctx["chunks"]} == {c["id"] for c in ctx["candidates"] if c["status"] == "chosen"}
    assert all(c["rerank_score"] is None for c in ctx["candidates"])  # FakeModels has no reranker
    assert [c["id"] for c in dbg["corpus_chunks"]] == ["chunk_00000", "chunk_00001"]
    assert set(dbg["corpus_chunks"][0]) == {"id", "section", "page", "type", "role", "text"}
    assert set(llms) == {"summarize", "check"}
    assert dbg["synthesis_truncation"] is None and "truncation" not in ctx  # checked, nothing cut off


def test_main_writes_a_cut_off_synthesis_to_the_debug_file(stage3, monkeypatch):
    real = sv2.synthesize
    monkeypatch.setattr(
        sv2,
        "synthesize",
        lambda answers, llm, kept=None, verify=True, truncation=None: real(
            answers, StubLLM({"text": cut("**Core Claim:** Foo")}), kept, verify, truncation
        ),
    )
    _, dbg, _ = stage3("--no-row-check")
    assert dbg["synthesis_truncation"]["truncated"] and dbg["synthesis_truncation"]["call"] == "synthesis"


def test_main_full_run_synthesises_and_can_keep_citations(stage3):
    md, dbg, _ = stage3("--keep-citations", "--no-row-check")
    assert md.startswith("# Paper Summary\n\n## At a Glance\n")
    assert md.count("### ") == len(sv2.SUMMARY_SCHEMA) and "[E1]" in md
    assert list(dbg["field_answers"]) == list(sv2.SUMMARY_SCHEMA)


def test_main_rejects_an_unknown_field(stage3):
    with pytest.raises(SystemExit, match="Unknown field 'nope'"):
        stage3("--field", "nope")


def test_main_refuses_an_empty_graph(monkeypatch, tmp_path):
    import neo4j

    driver, _ = neo4j_mock(lambda q, p: [])
    monkeypatch.setattr(neo4j.GraphDatabase, "driver", lambda *a, **k: driver)
    monkeypatch.setattr(sys, "argv", ["summarize_v2.py", "--output", str(tmp_path / "o.md")])
    with pytest.raises(SystemExit, match="No chunks in Neo4j"):
        sv2.main()


# ─────────────────────────────────────────────
# Unverified numbers: the marker, the diagnosis, the debug-file summary
# ─────────────────────────────────────────────
TABLE_EV = (
    "[E1] table (4 Results, p.9) Table 3: Edit distances\nColumns: Model | Tokens | Edit\n"
    "Small — Tokens: 100; Edit: 0.221\nLarge — Tokens: 400; Edit: 0.138"
)
WRONG_ROW = "With only 100 vision tokens it yields 0.138 overall [E1]."
NO_ROWS = sv2.RowVerdicts(verdicts=[])


def test_the_marker_is_greppable_and_survives_citation_stripping():
    assert UNVERIFIED_MARK == " ⚠[unverified]" and sv2.UNVERIFIED_MARK is UNVERIFIED_MARK
    llm = StubLLM({"text": "Score 99.9% [E1] and 88.8 [E1][G1]."})
    answer, info = sv2.answer_field("results", "q", "t", "p", "[E1] 97.3", llm, verify=True)
    assert answer == f"Score 99.9%{UNVERIFIED_MARK} [E1] and 88.8{UNVERIFIED_MARK} [E1][G1]."
    assert sv2._CITE.sub("", answer).strip() == f"Score 99.9%{UNVERIFIED_MARK} and 88.8{UNVERIFIED_MARK}."
    assert info["citations"] == ["E1", "G1"]
    assert [(e["number"], e["kind"]) for e in info["unsupported_kept"]] == [
        ("99.9", "not_in_evidence"),
        ("88.8", "not_in_evidence"),
    ]
    assert info["unsupported_kept"][0]["sentence"] == "Score 99.9% and 88.8."


def test_the_marker_follows_a_number_written_with_thin_space_groups():
    out, kept = sv2.mark_unverified("Gundam-M consumes\u202f1\u202f853\u202ftokens [E1].", ["1853"], [])
    assert out == f"Gundam-M consumes\u202f1\u202f853{UNVERIFIED_MARK}\u202ftokens [E1]."
    assert [k["number"] for k in kept] == ["1853"]


def test_the_marker_does_not_turn_a_following_parenthesis_into_a_link():
    out, kept = sv2.mark_unverified("Reaches 99.9(see [E1]) here [E1, 2].", ["99.9"], [])
    assert out == f"Reaches 99.9{UNVERIFIED_MARK} (see [E1]) here [E1, 2]." and len(kept) == 1


def test_a_repaired_number_is_not_marked():
    ev, _ = sv2.build_evidence(CHUNKS, [], [])
    llm = StubLLM({"text": ["FooNet reaches 99.9% [E1].", "FooNet reaches 97.3% [E1]."]})
    answer, info = sv2.answer_field("results", "q", "t", "p", ev, llm, verify=True)
    assert answer == "FooNet reaches 97.3% [E1]." and info["unsupported_kept"] == []


def test_nothing_is_marked_without_verify_or_when_everything_is_supported():
    llm = StubLLM({"text": "Score 99.9 [E1]."})
    answer, info = sv2.answer_field("results", "q", "t", "p", "[E1] 99.9", llm, verify=True)
    assert answer == "Score 99.9 [E1]." and info["unsupported_kept"] == []
    answer, info = sv2.answer_field("results", "q", "t", "p", "[E1] 97.3", llm, verify=False)
    assert answer == "Score 99.9 [E1]." and "unsupported_kept" not in info


def test_a_row_mismatch_that_survives_its_repair_is_marked():
    writer = StubLLM({"text": WRONG_ROW})  # the repair repeats the mistake
    checker = StubLLM({"RowVerdicts": NO_ROWS})
    answer, info = sv2.answer_field("results", "q", "t", "p", TABLE_EV, writer, verify=True, checker=checker)
    assert info["row_repaired"] and info["row_check"]["after_repair"]
    assert answer == f"With only 100 vision tokens it yields 0.138{UNVERIFIED_MARK} overall [E1]."
    assert info["unsupported_kept"] == [
        {"sentence": "With only 100 vision tokens it yields 0.138 overall.", "number": "0.138", "kind": "row_mismatch"}
    ]


def test_a_row_mismatch_is_marked_when_its_repair_call_fails():
    writer = StubLLM({"text": [WRONG_ROW, LLMUnavailable("quota")]})
    checker = StubLLM({"RowVerdicts": NO_ROWS})
    answer, info = sv2.answer_field("results", "q", "t", "p", TABLE_EV, writer, verify=True, checker=checker)
    assert "after_repair" not in info["row_check"] and answer.count(UNVERIFIED_MARK) == 1


def test_a_row_mismatch_repaired_away_is_not_marked():
    right = "The Large mode (400 tokens) reaches 0.138 [E1]."
    writer = StubLLM({"text": [WRONG_ROW, right]})
    checker = StubLLM({"RowVerdicts": NO_ROWS})
    answer, info = sv2.answer_field("results", "q", "t", "p", TABLE_EV, writer, verify=True, checker=checker)
    assert answer == right and info["unsupported_kept"] == []


def _chunks(**texts):
    return [
        sv2.ChunkRec(
            id=i, order=n, text=t, section="s", section_path="s", role="results", type="text", pages=[1], figure_type=""
        )
        for n, (i, t) in enumerate(texts.items())
    ]


def _entry(number, kind="not_in_evidence"):
    return {"sentence": f"It scores {number}.", "number": number, "kind": kind}


def test_diagnose_classifies_where_a_kept_number_was_found():
    index = sv2.number_index(
        _chunks(
            c1="alpha 11.1",
            c2="beta 22.2 and 33.3",
            c3="gamma 44.4",
            c4="delta 44.4",
            c5="eps 55.5 55.5",
            c6="a 66.6",
            c7="b 66.6",
            c8="c 66.6",
            c9="d 66.6",
            c10="e 66.6",
            c11="f 66.6",
        )
    )
    candidates = [
        {"id": "c1", "status": "chosen"},
        {"id": "c2", "status": "budget"},
        {"id": "c3", "status": "near_duplicate"},
        {"id": "c10", "status": "chosen"},
    ]
    kept = [
        _entry("99.9"),
        _entry("55.5"),
        _entry("33.3"),
        _entry("44.4"),
        _entry("11.1", "row_mismatch"),
        _entry("66.6"),
    ]
    by = {e["number"]: e for e in sv2.diagnose_unsupported(kept, index, candidates)}
    assert (by["99.9"]["where_found"], by["99.9"]["chunk_ids"], by["99.9"]["status"]) == ("not_in_corpus", [], None)
    assert (by["55.5"]["where_found"], by["55.5"]["chunk_ids"]) == ("in_corpus_not_candidate", ["c5"])
    assert (by["33.3"]["where_found"], by["33.3"]["chunk_ids"], by["33.3"]["status"]) == (
        "candidate_dropped",
        ["c2"],
        "budget",
    )
    # in a dropped candidate and in a chunk that never was one: the candidate is listed first
    assert (by["44.4"]["where_found"], by["44.4"]["chunk_ids"], by["44.4"]["status"]) == (
        "candidate_dropped",
        ["c3", "c4"],
        "near_duplicate",
    )
    assert (by["11.1"]["where_found"], by["11.1"]["chunk_ids"], by["11.1"]["status"]) == (
        "in_evidence_other_row",
        ["c1"],
        None,
    )
    # six chunks hold 66.6: the list is capped, the candidate first
    assert len(by["66.6"]["chunk_ids"]) == sv2.MAX_KEPT_CHUNK_IDS and by["66.6"]["chunk_ids"][0] == "c10"
    assert all({"sentence", "number", "kind"} <= set(e) for e in by.values())


def test_diagnose_a_synthesis_number_found_only_in_chosen_evidence():
    index = sv2.number_index(_chunks(c1="alpha 11.1"))
    [e] = sv2.diagnose_unsupported([_entry("11.1")], index, [{"id": "c1", "status": "chosen"}])
    assert e["where_found"] == "in_other_field_evidence" and e["chunk_ids"] == ["c1"]


def test_unsupported_summary_counts_by_where_found_and_field():
    empty = {"total": 0, "by_where_found": {}, "by_kind": {}, "by_field": {}, "by_field_where_found": {}}
    assert sv2.unsupported_summary({}) == empty
    kept = {
        "results": [
            {"where_found": "not_in_corpus", "kind": "not_in_evidence"},
            {"where_found": "candidate_dropped", "kind": "not_in_evidence"},
            {"where_found": "candidate_dropped", "kind": "not_in_evidence"},
        ],
        "synthesis": [{"where_found": "in_evidence_other_row", "kind": "row_mismatch"}],
    }
    assert sv2.unsupported_summary(kept) == {
        "total": 4,
        "by_where_found": {"not_in_corpus": 1, "candidate_dropped": 2, "in_evidence_other_row": 1},
        "by_kind": {"not_in_evidence": 3, "row_mismatch": 1},
        "by_field": {"results": 3, "synthesis": 1},
        "by_field_where_found": {
            "results": {"not_in_corpus": 1, "candidate_dropped": 2},
            "synthesis": {"in_evidence_other_row": 1},
        },
    }


def test_synthesis_marks_numbers_missing_from_the_field_answers():
    reply = "**Core Claim:** FooNet is fast.\n**Key Method:** x\n**Best Result:** FooNet hits 99.1% on Fox.\n**Why It Matters:** z"
    kept: list = []
    out = sv2.synthesize({"results": "FooNet reaches 97.3%."}, StubLLM({"text": reply}), kept)
    assert out == reply.replace("99.1%", f"99.1%{UNVERIFIED_MARK}")
    assert kept == [
        {"sentence": "**Best Result:** FooNet hits 99.1% on Fox.", "number": "99.1", "kind": "not_in_evidence"}
    ]
    assert sv2._CITE.sub("", out) == out  # citation stripping leaves it alone


def test_synthesis_reads_thin_space_numbers_in_the_field_answers_as_one_number():
    reply = "**Best Result:** Gundam-M uses 1\u202f853 tokens."
    kept: list = []
    out = sv2.synthesize({"comparisons": "Gundam-M (1\u202f853 tokens) wins."}, StubLLM({"text": reply}), kept)
    assert out == reply and kept == []  # json.dumps would escape U+202F and split 1 853 into 1, 202f, 853


def test_synthesis_keeps_a_marker_the_model_copied_and_marks_nothing_when_supported():
    copied = f"**Best Result:** FooNet hits 97.3%{UNVERIFIED_MARK} on Fox."
    answers = {"results": f"FooNet reaches 97.3%{UNVERIFIED_MARK}."}
    kept: list = []
    assert sv2.synthesize(answers, StubLLM({"text": copied}), kept) == copied and kept == []
    assert UNVERIFIED_MARK.strip() in sv2.SYNTHESIS_SYSTEM
    clean = "**Best Result:** FooNet hits 97.3% on Fox."
    assert sv2.synthesize({"results": "FooNet reaches 97.3%."}, StubLLM({"text": clean}), kept) == clean
    assert kept == []


def test_synthesis_is_not_marked_without_verify():
    reply = "**Best Result:** FooNet hits 99.1%."
    assert sv2.synthesize({"r": "x 97.3"}, StubLLM({"text": reply}), [], verify=False) == reply


PICTURE_ROW = {
    "id": "chunk_00002",
    "ord": 2,
    "text": "[RESULT_CHART] Bars show 42.5 on Fox.",
    "section": "4 Results",
    "path": "4 Results",
    "role": "results",
    "type": "picture",
    "page": 7,
    "pages": [7],
    "ftype": "RESULT_CHART",
    "emb": None,
}
SYNTH_REPLY = "**Core Claim:** x\n**Key Method:** y\n**Best Result:** FooNet hits 99.1%.\n**Why It Matters:** z"


@pytest.fixture
def stage3_unverified(monkeypatch, tmp_path):
    """main() on a 2-chunk paper plus a chart. Every field answer carries 88.8 (in no chunk) and 42.5
    (only in the chart, which --no-figures keeps out of the evidence); the synthesis adds 99.1."""
    import neo4j

    driver, _ = neo4j_mock(lambda q, p: _graph_rows(q, p) + ([PICTURE_ROW] if "MATCH (c:Chunk)" in q else []))
    monkeypatch.setattr(neo4j.GraphDatabase, "driver", lambda *a, **k: driver)
    monkeypatch.setattr(sv2, "Models", lambda use_rerank=True: FakeModels())

    def reply(prompt, images):
        if prompt.startswith("Generate the At a Glance"):
            return SYNTH_REPLY
        return "FooNet reaches 88.8% and 42.5 on the chart [E1]."

    monkeypatch.setattr(sv2, "LLM", lambda purpose: StubLLM({"text": reply, "RowVerdicts": NO_ROWS}))
    out, dbg = tmp_path / "summary.md", tmp_path / "debug.json"

    def run(*extra):
        argv = ["summarize_v2.py", "--output", str(out), "--debug-output", str(dbg), "--no-graph", "--no-figures"]
        monkeypatch.setattr(sys, "argv", [*argv, *extra])
        sv2.main()
        return out.read_text(), json.loads(dbg.read_text())

    return run


def test_main_marks_diagnoses_and_summarises_the_unverified_numbers(stage3_unverified):
    md, dbg = stage3_unverified()
    # fields whose retrieval found nothing answer "Insufficient context" and have nothing to mark
    n = sum(bool(c.get("unsupported_kept")) for c in dbg["field_contexts"].values())
    assert 3 <= n < len(sv2.SUMMARY_SCHEMA)
    marked = f"FooNet reaches 88.8%{UNVERIFIED_MARK} and 42.5{UNVERIFIED_MARK} on the chart."
    assert md.count(marked) == n and f"99.1%{UNVERIFIED_MARK}" in md and "[E1]" not in md  # survives stripping
    ctx = dbg["field_contexts"]["results"]
    assert ctx["figure_candidates"] == []  # --no-figures skips the ranking pool
    assert (
        ctx["answer_with_citations"].endswith("on the chart [E1].") and UNVERIFIED_MARK in ctx["answer_with_citations"]
    )
    assert [(e["number"], e["where_found"], e["chunk_ids"]) for e in ctx["unsupported_kept"]] == [
        ("88.8", "not_in_corpus", []),
        ("42.5", "in_corpus_not_candidate", ["chunk_00002"]),
    ]
    assert [(e["number"], e["where_found"]) for e in dbg["synthesis_unsupported_kept"]] == [("99.1", "not_in_corpus")]
    s = dbg["unsupported_summary"]
    assert s["total"] == 2 * n + 1
    assert s["by_where_found"] == {"not_in_corpus": n + 1, "in_corpus_not_candidate": n}
    assert s["by_field"]["results"] == 2 and s["by_field"]["synthesis"] == 1 and len(s["by_field"]) == n + 1


def test_main_reports_nothing_unverified_when_every_number_is_supported(stage3):
    md, dbg, _ = stage3("--no-row-check")
    assert UNVERIFIED_MARK not in md
    assert dbg["unsupported_summary"]["total"] == 0 and dbg["synthesis_unsupported_kept"] == []
    assert all(c.get("unsupported_kept", []) == [] for c in dbg["field_contexts"].values())


def test_main_persists_figure_pool_and_exact_prompt_text(monkeypatch, tmp_path):
    import neo4j

    pictures = [dict(PICTURE_ROW, id=f"fig{i}", ord=i + 2, text=f"Chart {i}. " + "background " * 300) for i in range(3)]
    driver, _ = neo4j_mock(lambda q, p: _graph_rows(q, p) + (pictures if "MATCH (c:Chunk)" in q else []))
    monkeypatch.setattr(neo4j.GraphDatabase, "driver", lambda *a, **k: driver)
    monkeypatch.setattr(sv2, "Models", lambda use_rerank=True: FakeModels())
    monkeypatch.setattr(sv2, "LLM", lambda purpose: StubLLM({"text": "FooNet reaches 97.3% [E1]."}))
    out, debug = tmp_path / "summary.md", tmp_path / "debug.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "summarize_v2.py",
            "--field",
            "results",
            "--no-graph",
            "--no-verify",
            "--output",
            str(out),
            "--debug-output",
            str(debug),
        ],
    )
    sv2.main()
    ctx = json.loads(debug.read_text())["field_contexts"]["results"]
    assert [c["status"] for c in ctx["figure_candidates"]] == ["chosen", "chosen", "max_figures"]
    assert [c["id"] for c in ctx["figure_candidates"][:2]] == [r["id"] for r in ctx["figure_refs"]]
    assert ctx["figures"] == [p["text"][:2500] for p in pictures[:2]]


# ─────────────────────────────────────────────
# FYP-132: values of [G#] comparison lines traced to their own rows
# ─────────────────────────────────────────────
CMP_LINE = sv2.GraphFact(
    "edit distance on Bench [Chinese / overall] (lower is better) (p.11): "
    "**FooNet [Tokens=1853; Mode=Turbo-M †200dpi]: 0.157** | BarNet †200dpi [Tokens=5545]: 0.16 | "
    "**FooNet [Tokens=795; Mode=Turbo]: 0.181** | **FooNet [Tokens=256; Valid Tokens=182; Mode=Base]: 0.24** | "
    "BazNet [Tokens=6790]: 0.238",
    ["chunk_00047"],
    kind="comparison",
)
CMP_EV = sv2.build_evidence(
    [{"id": "chunk_00001", "text": "FooNet compresses text into vision tokens."}], [], [CMP_LINE]
)[0]


def test_comparison_lines_become_row_check_cells_with_their_owner():
    cells = [c for c in sv2.evidence_cells(CMP_EV) if c.value == "0.157"]
    assert [(c.eid, c.row, c.column) for c in cells] == [
        ("G1", "FooNet [Tokens=1853; Mode=Turbo-M †200dpi]", "edit distance on Bench [Chinese / overall]")
    ]
    assert "comparison line G1" in cells[0].line


@pytest.mark.parametrize(
    "answer, number",
    [
        ("FooNet attains 0.157 with 1,853 tokens in Base mode [G1].", "0.157"),  # the DeepSeek abstract error
        ("The Turbo mode reaches 0.157 on Chinese overall [G1].", "0.157"),  # Turbo is not Turbo-M
        ("In Turbo‑M mode FooNet reaches 0.24 [G1].", "0.24"),  # non-breaking hyphen
    ],
)
def test_a_comparison_value_given_to_another_mode_is_a_definite_mismatch(answer, number):
    (m,) = sv2.comparison_owner_mismatches(answer, CMP_EV)
    assert m["number"] == number and m["sentence"] == sv2._CITE.sub("", answer).strip()
    assert "edit distance on Bench [Chinese / overall] (G1)" in m["correct"]
    (d,) = [x for x in sv2.row_check(answer, CMP_EV, None)[0] if x["number"] == number]
    assert d["correct"] == m["correct"]  # the deterministic part needs no checker reply


@pytest.mark.parametrize(
    "answer",
    [
        "The Turbo‑M mode reaches 0.157 on Chinese overall [G1].",
        "FooNet reaches 0.157 with 1,853 tokens [G1].",  # model only: not specific
        "Turbo-M's 0.157 beats the Base mode's 0.24 [G1].",  # a contrast naming both owners
        "Base and Turbo-M score 0.24 and 0.157 [G1].",
        "The Turbo mode reaches 0.181, behind BarNet at 0.16 [G1].",
        "The Base mode reaches 0.24, while the strongest baseline reaches 0.16 [G1].",  # an unnamed baseline
        "Turbo-M reaches 0.157, a large margin over the rest [G1].",  # "large" is not a mode here
        "BazNet scores 0.238 [G1].",
    ],
)
def test_correct_comparison_attributions_survive(answer):
    assert sv2.comparison_owner_mismatches(answer, CMP_EV) == []


def test_a_misattributed_comparison_value_is_repaired_by_the_writer():
    wrong = "FooNet attains 0.157 with 1,853 tokens in Base mode [G1]."
    right = "FooNet attains 0.157 with 1,853 tokens in Turbo-M mode [G1]."
    writer = StubLLM({"text": [wrong, right]})
    checker = StubLLM({"RowVerdicts": NO_ROWS})
    answer, info = sv2.answer_field(
        "abstract", "q", "t", "FooNet", CMP_EV, writer, verify=True, checker=checker, fact_plan=False
    )
    assert answer == right and info["row_repaired"] and info["unsupported_kept"] == []
    assert info["row_check"]["mismatches"][0]["number"] == "0.157"
    assert info["row_check"]["after_repair"] == []
    repair = writer.calls[-1]["prompt"]
    assert "0.157 belongs to FooNet [Tokens=1853; Mode=Turbo-M †200dpi]" in repair


def test_a_misattributed_comparison_value_that_survives_its_repair_is_marked():
    wrong = "FooNet attains 0.157 with 1,853 tokens in Base mode [G1]."
    writer = StubLLM({"text": wrong})  # the repair repeats it
    checker = StubLLM({"RowVerdicts": NO_ROWS})
    answer, info = sv2.answer_field(
        "abstract", "q", "t", "FooNet", CMP_EV, writer, verify=True, checker=checker, fact_plan=False
    )
    assert answer == f"FooNet attains 0.157{UNVERIFIED_MARK} with 1,853 tokens in Base mode [G1]."
    assert [(k["number"], k["kind"]) for k in info["unsupported_kept"]] == [("0.157", "row_mismatch")]


def test_a_correct_comparison_attribution_triggers_no_repair():
    right = "The Turbo-M mode reaches 0.157, ahead of the Base mode's 0.24 [G1]."
    writer = StubLLM({"text": right})
    checker = StubLLM({"RowVerdicts": NO_ROWS})
    answer, info = sv2.answer_field(
        "abstract", "q", "t", "FooNet", CMP_EV, writer, verify=True, checker=checker, fact_plan=False
    )
    assert answer == right and not info.get("row_repaired") and info["row_check"]["mismatches"] == []
    assert len(writer.calls) == 1


# ── review papers: results belong to the cited studies, not to the paper ────────
def test_review_prompt_names_the_paper_kind_and_drops_the_main_system():
    llm = StubLLM({"text": "Shi et al. report 98.77% [E1]."})
    sv2.answer_field("results", "q", "A Review", "CNN", "[E1] x 98.77", llm, verify=False, review=True)
    call = llm.calls[0]
    assert "Paper kind: literature review" in call["prompt"]
    assert "Likely main model/system" not in call["prompt"] and "CNN" not in call["prompt"].split("EVIDENCE")[0]
    assert "Question: " + sv2.paper_kind.REVIEW_QUESTIONS["results"] in call["prompt"]
    assert sv2.paper_kind.REVIEW_RULES in call["system"]


def test_review_prompt_skips_the_method_contracts_and_the_fact_plan():
    ev = "[E1] The model has 12 layers and 1.84 million parameters, trained on 4,000 images for 100 epochs."
    llm = StubLLM({"text": "A cited study used 12 layers [E1]."})
    sv2.answer_field("training", "q", "t", "", ev, llm, verify=False, review=True)
    prompt, system = llm.calls[0]["prompt"], llm.calls[0]["system"]
    assert "FACT PLAN" not in prompt and "CHECKLIST" not in prompt
    assert system.startswith(sv2.FIELD_SYSTEM.split("- Write 3-5")[0].rstrip())
    assert sv2.FIELD_CONTRACTS["training"]["contract"] not in system


def test_method_prompt_is_unchanged_by_the_review_option():
    llm = StubLLM({"text": "ok"})
    sv2.answer_field("abstract", "Q?", "T", "FooNet", "[E1] x", llm, verify=False)
    assert llm.calls[0]["system"] == sv2.field_system("abstract")
    assert llm.calls[0]["prompt"].startswith("Paper: T\nLikely main model/system (auto-detected): FooNet\nQuestion: Q?")


def test_review_synthesis_adds_the_review_rules():
    llm = StubLLM({"text": "**Core Claim:** x"})
    sv2.synthesize({"abstract": "a"}, llm, review=True)
    assert sv2.paper_kind.REVIEW_SYNTHESIS_RULES in llm.calls[0]["system"]
    llm2 = StubLLM({"text": "**Core Claim:** x"})
    sv2.synthesize({"abstract": "a"}, llm2)
    assert llm2.calls[0]["system"] == sv2.SYNTHESIS_SYSTEM


def test_main_records_a_method_paper_as_one(stage3):
    _, dbg, llms = stage3("--field", "results")
    assert dbg["paper_kind"]["kind"] == "method" and dbg["paper_kind"]["review_cues"] == []
    assert "Paper kind" not in llms["summarize"].calls[0]["prompt"]


def test_main_with_a_review_asks_review_questions_and_synthesises_with_review_rules(stage3, monkeypatch):
    monkeypatch.setenv("PAPER_KIND", "review")
    _, dbg, llms = stage3("--no-row-check")
    assert dbg["paper_kind"]["kind"] == "review" and dbg["primary_model"] == ""
    prompts = [c["prompt"] for c in llms["summarize"].calls]
    assert all("Paper kind: literature review" in p for p in prompts[:-1])  # the last call is the synthesis
    assert sv2.paper_kind.REVIEW_SYNTHESIS_RULES in llms["summarize"].calls[-1]["system"]


def test_sentence_split_does_not_break_after_et_al_with_a_narrow_no_break_space():
    # gpt-oss writes "et al." : the cap then cut a review's answer mid-list at "Di et al."
    text = "The seismic texture network of Di et al. (2019) uses 27 layers [E4]. It was trained on F3 [E5]."
    assert sv2._answer_sentences(text) == [
        "The seismic texture network of Di et al. (2019) uses 27 layers [E4].",
        "It was trained on F3 [E5].",
    ]


@pytest.mark.parametrize(
    "raw, known, clean",
    [
        ("Shi et al. report it (E2‑E3).", {"E2", "E3"}, "Shi et al. report it [E2, E3]."),
        ("It holds (E4, E6).", {"E4", "E6"}, "It holds [E4, E6]."),
        ("It holds (E7).", {"E7"}, "It holds [E7]."),
        ("A range (E2-E4) is covered.", {"E2", "E3", "E4"}, "A range [E2, E3, E4] is covered."),
        ("Traps oil and gas[METHODOLOGY_FIGURE].", None, "Traps oil and gas."),
        (
            "A 100 (E1) in the text stays a number 3 (see Eq. 2).",
            {"E1"},
            "A 100 [E1] in the text stays a number 3 (see Eq. 2).",
        ),
    ],
)
def test_normalise_citations_maps_parenthesised_ids_and_drops_figure_type_tags(raw, known, clean):
    assert sv2._normalise_citations(raw, known) == clean


def test_review_system_prompt_keeps_the_fields_length_line_but_not_its_contract():
    system = sv2.field_system("architecture", review=True)
    assert sv2.FIELD_CONTRACTS["architecture"]["length"] in system
    assert sv2.FIELD_CONTRACTS["architecture"]["contract"] not in system
    assert "Write 3-5 sentences" not in system
    assert sv2.field_system("abstract", review=True).endswith(sv2.paper_kind.REVIEW_RULES)
