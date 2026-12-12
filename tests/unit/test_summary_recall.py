"""Evidence policies and graph expansion are offline and paper-independent."""

import pytest

import fact_plan as fp
import summarize_v2 as sv
from summary_expansion import expand_passages
from summary_policy import EVIDENCE_POLICY_VERSION, estimate_tokens, evidence_policy
from tests.fixtures.fakes import FakeModels, StubLLM
from tests.unit.test_summarize_v2_retrieval import corpus_of, rec


def test_gemini_policy_removes_seven_chunk_cutoff_and_mixed_chain_stays_small():
    policy = evidence_policy(["gemini:gemini-3.8-flash"])
    chunks = [
        rec(i, f"Training hardware GPU{i} batch optimizer data {i} unique{i}", role="training") for i in range(12)
    ]
    chosen = sv.retrieve("training", "training", corpus_of(chunks), FakeModels(), policy=policy)
    assert len(chosen) > 7
    assert policy.max_chunks > 7
    assert evidence_policy(["gemini:gemini-3.8-flash", "groq:qwen/qwen3.8-27b"]).name == "legacy"
    assert evidence_policy(["gemini:unknown"]).name == "legacy"


def test_the_default_ranked_policy_is_evidence_2_28_passages_28000_characters_32000_tokens(monkeypatch):
    """FYP-206, measured offline (docs/design/summary_recall.md -> Evidence budgets). A change here is a new policy
    version: every run records `version`, so runs before and after stay distinguishable."""
    chain = ["gemini:gemini-3.5-flash-lite"]
    p = evidence_policy(chain)
    assert (p.name, p.version, p.scope) == (
        "gemini",
        "evidence/2",
        "ranked",
    ) and EVIDENCE_POLICY_VERSION == "evidence/2"
    assert (p.total_tokens, p.chunk_chars, p.max_chunks, p.expansion_cap) == (32000, 28000, 28, 12)
    assert p.repair_reserve == 3000
    assert p.check("x", "s", 2400)["version"] == "evidence/2"  # the allocation record `main` stores per field
    monkeypatch.setenv("V2_SUMMARY_PROMPT_TOKENS", "24000")  # an override keeps the share: total x 7/8
    q = evidence_policy(chain)
    assert (q.total_tokens, q.chunk_chars, q.max_chunks) == (24000, 21000, 28)
    monkeypatch.delenv("V2_SUMMARY_PROMPT_TOKENS")
    monkeypatch.setenv("V2_EVIDENCE_SCOPE", "body")  # the opt-in body scope keeps its own budgets
    b = evidence_policy(chain)
    assert (b.total_tokens, b.chunk_chars, b.max_chunks) == (48000, 28000, 14)
    monkeypatch.delenv("V2_EVIDENCE_SCOPE")
    legacy = evidence_policy([])
    assert (legacy.version, legacy.chunk_chars, legacy.max_chunks) == ("legacy/1", 7000, 7)


def test_evidence_1_budgets_reproduce_the_old_ranked_policy_and_unknown_values_raise(monkeypatch):
    chain = ["gemini:gemini-3.5-flash-lite"]
    monkeypatch.setenv("V2_EVIDENCE_BUDGETS", "evidence/1")
    p = evidence_policy(chain)
    assert (p.total_tokens, p.chunk_chars, p.max_chunks, p.expansion_cap, p.version) == (
        24000,
        14000,
        14,
        12,
        "evidence/1",
    )
    assert evidence_policy(chain, "evidence/2").max_chunks == 28  # an explicit argument wins over the variable
    monkeypatch.setenv("V2_SUMMARY_PROMPT_TOKENS", "32000")  # the total still overrides under either version
    assert (evidence_policy(chain).total_tokens, evidence_policy(chain).chunk_chars) == (32000, 18666)
    monkeypatch.setenv("V2_EVIDENCE_BUDGETS", "evidence/3")
    with pytest.raises(ValueError, match="V2_EVIDENCE_BUDGETS"):
        evidence_policy(chain)
    with pytest.raises(ValueError, match="V2_EVIDENCE_BUDGETS"):
        evidence_policy([])  # checked for every chain, like V2_EVIDENCE_SCOPE


def test_policy_bounds_rendered_prompt_headers_graph_figures_and_oversize():
    policy = evidence_policy(["gemini:gemini-3.5-flash-lite"])
    assert estimate_tokens("汉字") >= 3
    policy.check("x", "s", 2400)
    with pytest.raises(ValueError, match="prompt allocation"):
        policy.check("x" * (policy.total_tokens * 3), "s", 2400)
    huge = rec(0, "hardware " * (policy.chunk_chars + 1), role="training")
    chosen = sv.retrieve("training", "hardware", corpus_of([huge]), FakeModels(), policy=policy)
    assert chosen == []  # Expanded policy never admits an oversized first passage.


def test_field_aware_bounded_section_entity_and_provenance_expansion():
    chunks = [
        {"id": "seed", "section": "5 Training > 5.1 Data", "role": "training", "text": "Training data corpus Alpha."},
        {
            "id": "schedule",
            "section": "5 Training > 5.2 Schedule",
            "role": "training",
            "text": "We train on 8 GPUs for 100000 steps.",
        },
        {
            "id": "regularization",
            "section": "7 Settings",
            "role": "other",
            "text": "Alpha uses dropout 0.1 and label smoothing.",
        },
        {"id": "relation", "section": "8 Details", "role": "other", "text": "Beta optimizer uses Adam."},
        {"id": "irrelevant", "section": "6 Results", "role": "results", "text": "Alpha achieves accuracy."},
        {"id": "alien", "paper": "other", "section": "5 Training", "role": "training", "text": "Hardware GPUs."},
    ]
    mentions = [
        {"chunk": "seed", "name": "Alpha"},
        {"chunk": "regularization", "name": "Alpha"},
        {"chunk": "irrelevant", "name": "Alpha"},
        {"chunk": "relation", "name": "Beta"},
    ]
    relations = [{"src": "Alpha", "tgt": "Beta", "type": "USES", "source_chunks": ["seed", "relation"]}]
    found = expand_passages("training", ["seed"], chunks, mentions, relations, ["schedule", "alien"], cap=3)
    admitted = [r for r in found if r["status"] == "admitted"]
    assert {r["id"] for r in admitted} == {"schedule", "regularization", "relation"}
    assert all(r["seed"] == "seed" and r["path"] and r["subtopics"] for r in admitted)
    assert not any(r["id"] == "alien" and r["status"] == "admitted" for r in found)
    assert any(r["id"] == "irrelevant" and r["reason"] == "field_irrelevant" for r in found)
    limited = expand_passages("training", ["seed"], chunks, mentions, relations, [], cap=1)
    assert sum(r["status"] == "admitted" for r in limited) == 1


def test_legacy_policy_is_explicitly_replayable(monkeypatch):
    monkeypatch.setenv("V2_EVIDENCE_POLICY", "legacy")
    assert evidence_policy(["gemini:gemini-3.8-flash"]).max_chunks == 7


GROQ_CHAIN = ["groq:openai/gpt-oss-120b", "groq:qwen/qwen3.8-27b", "gemini:gemini-3.5-flash-lite"]


def test_a_narrow_chain_keeps_the_legacy_character_budget_but_may_fill_it():
    filled, replay = evidence_policy(GROQ_CHAIN), evidence_policy([])
    assert (filled.name, filled.chunk_chars, filled.total_tokens, filled.expansion_cap) == ("legacy", 7000, 16000, 0)
    assert filled.max_chunks == 10
    assert replay.max_chunks == 7  # no chain named (replays, tools): the historical caps


def test_forced_legacy_keeps_seven_chunks_for_any_chain(monkeypatch):
    monkeypatch.setenv("V2_EVIDENCE_POLICY", "legacy")
    assert evidence_policy(GROQ_CHAIN).max_chunks == 7


def test_short_chunks_fill_the_character_budget_and_keep_what_seven_chunks_chose():
    chunks = [
        rec(i, f"Training hardware GPU{i} batch optimizer data {i} unique{i}", role="training") for i in range(14)
    ]
    seven = sv.retrieve("training", "training", corpus_of(chunks), FakeModels(), policy=evidence_policy([]))
    filled = sv.retrieve("training", "training", corpus_of(chunks), FakeModels(), policy=evidence_policy(GROQ_CHAIN))
    assert len(seven) == 7 and len(filled) == 10
    assert {c["id"] for c in seven} <= {c["id"] for c in filled}


def test_filling_never_exceeds_the_character_budget():
    chunks = [
        rec(i, f"Training hardware GPU{i} optimizer unique{i} " + f"word{i} " * 240, role="training") for i in range(14)
    ]
    seven = sv.retrieve("training", "training", corpus_of(chunks), FakeModels(), policy=evidence_policy([]))
    filled = sv.retrieve("training", "training", corpus_of(chunks), FakeModels(), policy=evidence_policy(GROQ_CHAIN))
    assert [c["id"] for c in filled] == [c["id"] for c in seven]
    assert sum(len(c["text"]) for c in filled) <= sv.CHUNK_BUDGET_CHARS


def test_the_default_writer_chain_gets_the_expanded_gemini_policy():
    import llm_client

    chain = llm_client.LLM("summarize").chain
    assert all(m.startswith("gemini:") for m in chain)
    assert evidence_policy(chain).name == "gemini"


REGULARIZATION = (
    "[E1] (5 Training > Regularization) For the base model, dropout is 0.1. "
    "Training uses label smoothing of value 0.1.\n\n"
    "[E2] (5 Training > Optimizer) We used the Adam optimizer with beta = 0.9."
)


def test_regularization_is_required_and_source_condition_bound():
    plan = fp.build_plan("training", REGULARIZATION)
    regularization = [f for f in plan if f.requirement == "regularization" and f.priority == "required"]
    assert len(regularization) == 2
    assert any(f.requirement == "implementation" and f.priority == "required" for f in plan)
    missing = fp.coverage_report(plan, [], [], [])
    assert all(f.id in missing["required"]["never_written"] for f in regularization)
    assert fp.check_fact(regularization[0], ["The base configuration uses dropout 0.1 [E1]."]).status == "written"
    assert fp.check_fact(regularization[0], ["The big model uses dropout 0.1 [E1]."]).status == "misattributed"
    assert fp.check_fact(regularization[1], ["Label smoothing is set to 0.1 for training [E1]."]).status == "written"


def test_comparison_contract_all_fields_and_one_recovery(monkeypatch):
    monkeypatch.setenv("V2_SUMMARY_CONTRACT", "shared-190/1")
    for field in sv.SUMMARY_SCHEMA:
        assert "3-7 sentences" in sv.field_system(field)
        assert sv.field_contract(field)["max_words"] == 190
    llm = StubLLM(
        {
            "text": [
                "We train the model [E1].",
                "The base model uses dropout 0.1 [E1]. "
                "Training uses label smoothing of value 0.1 [E1]. The optimizer is Adam with beta = 0.9 [E2].",
            ]
        }
    )
    _, info = sv.answer_field("training", "How is it trained?", "t", "m", REGULARIZATION, llm, verify=False)
    assert len(llm.calls) == 2
    assert info["fact_rewrite"]["accepted"]
    assert info["contract"]["valid"]
    too_long = " ".join(["word"] * 195) + "."
    answer, info = sv.answer_field(
        "abstract", "q", "t", "m", "[E1] evidence", StubLLM({"text": too_long}), verify=False
    )
    assert sv._words(answer) <= 190
    assert not info["contract"]["valid"]  # Insufficient complete sentences, no fabricated filler.


def test_final_packing_accounts_for_all_rendered_prompt_parts(monkeypatch):
    monkeypatch.setenv("V2_SUMMARY_CONTRACT", "shared-190/1")
    monkeypatch.setenv("V2_SUMMARY_PROMPT_TOKENS", "8000")
    policy = evidence_policy(["gemini:gemini-3.8-flash"])
    chunks = [
        {"id": "large", "section": "Training " * 20, "text": "hardware " * 2000},
        {"id": "small", "section": "Training", "text": "The Adam optimizer uses batch size 512."},
    ]
    figures = [{"id": "f", "section": "Training", "text": "figure " * 2000}]
    facts = [sv.GraphFact("Model TRAINED_ON corpus " + "data " * 500, chunks=["small"])]
    kept, figs, graph, record = sv.budget_field("training", "q", "t", "m", chunks, figures, facts, policy)
    evidence = sv.build_evidence(kept, figs, graph)[0]
    prompt, system, _, _ = sv.field_prompt("training", "q", "t", "m", evidence)
    assert record["excluded"]
    assert record["estimated_prompt_tokens"] == estimate_tokens(prompt + system) + 128
    assert record["estimated_prompt_tokens"] + record["output_reserve"] <= policy.total_tokens
    assert all(c["text"] == chunks[1]["text"] for c in kept)  # Drop whole items, no serialized slicing.


def test_shared_contract_never_keeps_an_oversized_first_planned_sentence(monkeypatch):
    monkeypatch.setenv("V2_SUMMARY_CONTRACT", "shared-190/1")
    plan = fp.build_plan("training", "[E1] (Training) The batch size is 512.")
    draft = " ".join(["word"] * 200) + ". The batch size is 512 [E1]."
    kept, dropped = sv.trim_to_length("training", draft, plan)
    assert sv._words(kept) <= 190 and "512" in kept
    assert len(dropped) == 1


def test_condition_specific_facts_are_not_deduplicated_as_equal_numbers():
    evidence = "[E1] (Training) The base model uses dropout 0.1. The big model uses dropout 0.1."
    facts = [f for f in fp.build_plan("training", evidence) if f.requirement == "regularization"]
    assert len(facts) == 2
    assert {tuple(f.conditions) for f in facts} == {("base",), ("big",)}


def test_hardware_count_and_model_survive_the_plan():
    evidence = "[E1] (Training > Hardware) We trained on 8 NVIDIA P100 GPUs."
    plan = fp.build_plan("training", evidence)
    assert len(plan) == 1 and plan[0].priority == "required"
    assert any(q.unit == "gpu" and q.value == "8" for q in plan[0].quantities)
    assert fp.check_fact(plan[0], ["We train on 8 NVIDIA P100 GPUs [E1]."]).status == "written"
    assert fp.check_fact(plan[0], ["We train on 8 NVIDIA A100 GPUs [E1]."]).status != "written"


def test_a_citation_marker_is_not_a_setting_value():
    evidence = (
        "[E1] (5 Training > 5.4 Regularization) Residual Dropout We apply dropout [33] to the output "
        "of each sub-layer. For the base model, we use a rate of Pdrop = 0.1."
    )
    texts = [q.text for f in fp.build_plan("training", evidence) for q in f.quantities]
    assert not any("[33" in t for t in texts)
    assert any(t.endswith("0.1") for t in texts)


def test_an_underscored_warmup_setting_is_a_quantity():
    found = fp.quantities("We used warmup_steps = 4000.")
    assert [(q.value, q.unit) for q, _ in found] == [("4000", "warmup steps")]


SNAPSHOT = {
    "title": "FooNet: Fast Parsing",
    "chunks": [
        {
            "id": "c0",
            "order": 0,
            "section": "1 Intro",
            "section_path": ["1 Intro"],
            "role": "introduction",
            "text": "FooNet is a parser built on attention.",
        },
        {
            "id": "c1",
            "order": 1,
            "section": "5.1 Data",
            "section_path": ["5 Training", "5.1 Data"],
            "role": "training",
            "text": "FooNet is trained on the Bar corpus of 4.5 million sentence pairs.",
        },
        {
            "id": "c2",
            "order": 2,
            "section": "5.2 Hardware",
            "section_path": ["5 Training", "5.2 Hardware"],
            "role": "training",
            "text": "We trained FooNet on 8 NVIDIA P100 GPUs for 100,000 steps.",
        },
        {
            "id": "c3",
            "order": 3,
            "section": "6 Results",
            "section_path": ["6 Results"],
            "role": "results",
            "text": "FooNet reaches 28.4 BLEU on the Bar test set.",
        },
    ],
    "entities": {"FooNet": {"name": "FooNet", "type": "MODEL", "mention_count": 4}},
    "relations": [{"src": "FooNet", "tgt": "Bar corpus", "type": "TRAINED_ON", "source_chunks": ["c1"], "pages": [5]}],
    "mentions": [{"chunk": c, "name": "FooNet"} for c in ("c0", "c1", "c2", "c3")],
}


def test_main_runs_a_saved_graph_without_neo4j_and_records_policy_contract_and_reserve(monkeypatch, tmp_path):
    import json
    import sys

    import neo4j

    monkeypatch.setenv("V2_SUMMARY_CONTRACT", "shared-190/1")
    monkeypatch.setattr(neo4j.GraphDatabase, "driver", lambda *a, **k: pytest.fail("Neo4j must not be opened"))
    monkeypatch.setattr(sv, "Models", lambda use_rerank=True: FakeModels())
    reply = "FooNet parses text with attention [E1]. It is trained on a corpus [E1]. It reports results [E1]."

    class PinnedStub(StubLLM):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.chain = ["gemini:gemini-3.8-flash"]

    monkeypatch.setattr(
        sv, "LLM", lambda purpose: PinnedStub({"text": reply, "RowVerdicts": sv.RowVerdicts(verdicts=[])})
    )
    reserves = []
    real_answer = sv.answer_field

    def answer_field(*args, **kwargs):
        reserves.append(kwargs["reserve"])
        return real_answer(*args, **kwargs)

    monkeypatch.setattr(sv, "answer_field", answer_field)
    graph = tmp_path / "foo.graph.json"
    graph.write_text(json.dumps(SNAPSHOT))
    out, dbg = tmp_path / "summary.md", tmp_path / "debug.json"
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
            "--keep-citations",
            "--no-row-check",
        ],
    )
    sv.main()
    debug = json.loads(dbg.read_text())
    # every field leaves the later fields and the synthesis their attempts: 11, 10, ..., 1
    assert reserves == list(range(len(sv.SUMMARY_SCHEMA), 0, -1))
    assert debug["summary_contract"] == "shared-190/1" and debug["primary_model"] == "FooNet"
    training = debug["field_contexts"]["training"]
    assert training["evidence_policy"]["name"] == "gemini" and "estimated_prompt_tokens" in training["evidence_policy"]
    assert training["evidence_policy"]["version"] == "evidence/2"  # the debug file says which budgets packed the run
    assert training["contract"] == {
        "version": "shared-190/1",
        "words": 14,
        "sentences": 3,
        "failures": [],
        "valid": True,
    }
    assert isinstance(training["passage_expansion"], list)
    assert debug["completion"] == {"state": "complete"}
    assert out.read_text().count("### ") == len(sv.SUMMARY_SCHEMA)


def test_an_ordinal_or_pipeline_step_is_not_a_hardware_cue():
    from summary_expansion import passage_topics

    assert passage_topics("training", "Second, the step aligns slides with speech in each second.") == []
    assert passage_topics("training", "We trained on 8 NVIDIA P100 GPUs for 100,000 steps.") == [
        "hardware",
        "procedure",
    ]
    assert "hardware" in passage_topics("training", "The big models trained for 3.5 days.")


def test_a_failed_checker_call_is_recorded_not_counted_as_verified(monkeypatch):
    from llm_client import LLMUnavailable

    monkeypatch.setenv("V2_SUMMARY_CONTRACT", "shared-190/1")
    evidence = "[E1] (Results) Table 1 — Model: FooNet; BLEU: 28.4"
    writer = StubLLM({"text": "FooNet reaches 28.4 BLEU [E1]. It is fast [E1]. It is small [E1]."})
    checker = StubLLM({"RowVerdicts": LLMUnavailable("gemini:gemini-3.5-flash-lite: allowance exhausted")})
    _, info = sv.answer_field("results", "q", "t", "FooNet", evidence, writer, verify=True, checker=checker)
    if info["row_check"]["numbers_checked"]:
        assert info["row_check"]["checker_failed"] == ["gemini:gemini-3.5-flash-lite: allowance exhausted"]
    else:  # nothing for the LLM to judge: no call, so nothing failed
        assert checker.calls == [] and "checker_failed" not in info["row_check"]


@pytest.mark.parametrize(
    "sentence",
    [
        r"Regularization used dropout with $P_{\text{drop}} = 0.1$ and label smoothing of value $\epsilon_{ls} = 0.1$ [E9].",
        r"Residual dropout used a rate of $P_{drop} = 0.1$, and label smoothing of value $\epsilon_{ls} = 0.1$ [E9].",
    ],
)
def test_latex_written_regularization_settings_are_quantities(sentence):
    # the writers' LaTeX forms of the paper's "Pdrop = 0.1" and "label smoothing of value ϵls = 0.1"
    found = {(q.value, q.unit) for q, _ in fp.quantities(sentence)}
    assert found == {("0.1", "dropout"), ("0.1", "label smoothing")}


def test_a_pre_existing_plan_issue_does_not_block_a_rewrite_that_adds_facts(monkeypatch):
    # live 2026-10-23 (3.5 Flash-Lite, Attention training): an intro item restating "3.5 days on eight
    # GPUs" stays misattributed when the answer cites the hardware item; that blocked a rewrite adding
    # dropout and label smoothing. Only an issue the rewrite introduces may block it.
    monkeypatch.setenv("V2_SUMMARY_CONTRACT", "shared-190/1")
    evidence = (
        "[E1] (Abstract) On the WMT 2014 English-to-French task, our model reaches 41.8 BLEU after training "
        "for 3.5 days on eight GPUs.\n\n"
        "[E2] (5 Training > 5.2 Hardware) We trained on 8 GPUs; the big model trained for 3.5 days.\n\n"
        "[E3] (5 Training > 5.4 Regularization) We use label smoothing of value 0.1."
    )
    draft = "The big model trained for 3.5 days on 8 GPUs [E2]. Training is described [E2]. It ends [E2]."
    rewrite = (
        "The big model trained for 3.5 days on 8 GPUs [E2]. Training uses label smoothing of value 0.1 [E3]. "
        "It ends [E2]."
    )
    _, info = sv.answer_field("training", "q", "t", "m", evidence, StubLLM({"text": [draft, rewrite]}), verify=False)
    assert info["fact_rewrite"]["accepted"], info["fact_rewrite"]
    # a rewrite that introduces a new wrong attribution is still rejected
    wrong = (
        "The big model trained for 3.5 days on 8 GPUs [E2]. Training uses label smoothing of value 0.1 [E2]. It ends."
    )
    _, info = sv.answer_field("training", "q", "t", "m", evidence, StubLLM({"text": [draft, wrong]}), verify=False)
    assert not info["fact_rewrite"]["accepted"]
