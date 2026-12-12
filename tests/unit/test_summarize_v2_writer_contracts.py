"""
The results / comparisons / architecture answer contracts (FYP-67): their system prompts, the
evidence-derived row and configuration CHECKLISTs, and that both reach the initial and repair prompts
without adding a call. The frozen evidence is what the writer saw in the FYP-8 three-paper run
(tests/fixtures/summary_writer_fyp8.json); the LLM is a StubLLM.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import summarize_v2 as sv2
from tests.fixtures.fakes import StubLLM

FIXTURE = json.loads((Path(__file__).parent.parent / "fixtures" / "summary_writer_fyp8.json").read_text())
PAPERS = FIXTURE["papers"]
WRITER_FIELDS = ("architecture", "results", "comparisons")


def frozen(paper: str, field: str) -> tuple[str, str]:
    """(evidence exactly as the writer saw it, the run's auto-detected main system)."""
    c = PAPERS[paper]["fields"][field]
    facts = [sv2.GraphFact(g["text"], g["chunks"]) for g in c["graph"]]
    return sv2.build_evidence(c["chunks"], c["figures"], facts)[0], PAPERS[paper]["primary"]


def checklist(paper: str, field: str) -> str:
    evidence, primary = frozen(paper, field)
    return sv2.evidence_checklist(field, evidence, primary)


def before(paper: str, field: str) -> str:
    return PAPERS[paper]["fields"][field]["answer_before"]


def sentences(text: str) -> list[str]:
    return re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)


# Facts the frozen evidence supports, as row-aware checks: a number counts only next to its own row
# label or condition in one sentence (or one checklist line), never by co-occurring somewhere.
def states(text: str, *patterns: str) -> bool:
    units = sentences(text) + text.splitlines()
    return any(all(re.search(p, u, re.I) for p in patterns) for u in units)


TREE_SEARCH_ABLATION = (r"tree", r"2\.85", r"2\.73")  # Paper2Video Table 5: design 2.85 → 2.73 w/o tree search
HUMAN_QUIZ = (r"human", r"0\.738", r"0\.908")  # Paper2Video Table 2: HumanMade quiz accuracies
IP_MEMORY = (r"memory|IP\b", r"50\.0\s?%")  # Paper2Video Table 2: PaperTalk IP Memory
BASE_SIZES = (r"512", r"2048", r"\b8\b", r"\b64\b")  # Attention Table 3 base row: d_model, d_ff, h, d_k


# ─────────────────────────────────────────────
# The prompts
# ─────────────────────────────────────────────
@pytest.mark.parametrize("field", WRITER_FIELDS)
def test_contract_replaces_the_length_rule_and_keeps_the_grounding_rules(field):
    sysmsg = sv2.field_system(field)
    assert "3-5 sentences" not in sysmsg and "words in total" in sysmsg
    for rule in ("using ONLY the evidence", "End every sentence with the ids", "never claim the paper itself lacks it"):
        assert rule in sysmsg


@pytest.mark.parametrize("field", ["results", "comparisons"])
def test_results_contracts_ask_for_the_reference_and_keep_rows_apart(field):
    sysmsg = " ".join(sv2.field_system(field).split())
    assert "human, reference or upper-bound" in sysmsg and "same metric and condition" in sysmsg
    assert "Never put values measured under different conditions" in sysmsg


def test_results_contract_asks_for_the_ablation_and_no_repeated_abstract():
    sysmsg = sv2.field_system("results")
    assert "The key ablation" in sysmsg and "without the removed component" in " ".join(sysmsg.split())
    assert "Do not restate the abstract or the architecture" in sysmsg


def test_architecture_contract_asks_for_default_sizes_and_no_scores():
    sysmsg = sv2.field_system("architecture")
    assert "sizes of the default configuration" in sysmsg and "Do not report results or scores" in sysmsg


def test_evaluation_contract_asks_for_the_protocol_and_no_scores():
    # 2026-11-12 ensemble run: with no contract the evaluation answer spent 281 words on 20 scores and
    # left out which split was held out, which metric was primary and how predictions were made.
    sysmsg = " ".join(sv2.field_system("evaluation").split())
    assert "3-5 sentences" not in sysmsg and "at most 170 words in total" in sysmsg
    for rule in ("using ONLY the evidence", "End every sentence with the ids", "never claim the paper itself lacks it"):
        assert rule in sysmsg
    for ask in ("trained on and which is held out", "which metric is the primary one", "how predictions are produced"):
        assert ask in sysmsg
    assert "Do not report scores" in sysmsg
    assert sv2.FIELD_CONTRACTS["evaluation"]["max_words"] == 170 and not sv2.evidence_checklist("evaluation", "")


def test_budgets_are_not_longer_than_the_recorded_answers():
    budgets = {
        f: int(re.search(r"at most (\d+) words", sv2.FIELD_CONTRACTS[f]["length"]).group(1)) for f in WRITER_FIELDS
    }
    for field, budget in budgets.items():
        recorded = [len(re.sub(r"\[[EG]\d+\]", "", before(p, field)).split()) for p in PAPERS]
        assert budget <= sum(recorded) / len(recorded) + 5  # a cap near today's mean, not a licence to grow


def test_contracts_are_generic():
    text = json.dumps(sv2.FIELD_CONTRACTS)
    for term in ("PaperTalk", "Transformer", "DeepSeek", "HumanMade", "OmniDocBench", "BLEU", "Fox", "chunk_"):
        assert term not in text


# ─────────────────────────────────────────────
# The checklists on the frozen FYP-8 evidence
# ─────────────────────────────────────────────
@pytest.mark.parametrize("paper", list(PAPERS))
@pytest.mark.parametrize("field", WRITER_FIELDS)
def test_every_checklist_line_is_a_verbatim_piece_of_its_evidence(paper, field):
    evidence, _ = frozen(paper, field)
    lines = checklist(paper, field).splitlines()
    assert len(lines) <= sv2.CHECKLIST_ROW_MAX and len(set(lines)) == len(lines)
    for ln in lines:
        m = re.match(r"- \[(E\d+)\] (.*)", ln)
        assert m and len(m.group(2)) <= max(sv2.CHECKLIST_ROW_CHARS, sv2.CHECKLIST_SENTENCE_CHARS)
        assert m.group(2)[:80] in evidence.replace("\n", " ") or m.group(2)[:80] in evidence


def test_paper2video_results_checklist_has_the_reference_and_the_ablation_rows():
    cl = checklist("paper2video", "results")
    assert re.search(r"^- \[E6\] HumanMade — ", cl, re.M)
    assert re.search(r"^- \[E6\] PaperTalker GPT4\.1 \(w/o Tree Search\) — .*: 2\.73;", cl, re.M)
    assert re.search(r"^- \[E6\] PaperTalker GPT4\.1 — .*: 2\.85;", cl, re.M)


def test_paper2video_comparisons_checklist_has_the_human_row_and_ip_memory():
    cl = checklist("paper2video", "comparisons")
    assert states(cl, *HUMAN_QUIZ) and states(cl, r"PaperTalk GPT4\.1 —", *IP_MEMORY)


def test_attention_architecture_checklist_has_the_base_configuration_row():
    cl = checklist("attention", "architecture")
    assert cl.startswith("- [E6] base — N: 6; d_model: 512") and states(cl, *BASE_SIZES)
    assert "section 3.2" not in cl  # a cross-reference is not a size


def test_deepseek_architecture_checklist_has_the_parameter_counts():
    cl = checklist("deepseek", "architecture")
    assert "380M in parameters" in cl and "570M activated parameters" in cl and "2-layer convolutional" in cl


def test_deepseek_results_rows_are_the_main_system_modes():
    labels = [ln.split(" — ")[0] for ln in checklist("deepseek", "results").splitlines()]
    assert labels and all("(group: DeepSeek-OCR" in label for label in labels)


def test_results_rows_do_not_leak_into_the_architecture_checklist():
    assert checklist("paper2video", "architecture") == ""  # Table 5 scores name the main system but hold no sizes


# ─────────────────────────────────────────────
# Fixed-evidence before / after (docs/design/writer_contracts.md)
# ─────────────────────────────────────────────
@pytest.mark.parametrize(
    "paper, field, fact",
    [
        ("paper2video", "comparisons", HUMAN_QUIZ),
        ("paper2video", "comparisons", IP_MEMORY),
        ("attention", "architecture", BASE_SIZES),
    ],
)
def test_the_recorded_answer_lost_the_fact_and_the_new_prompt_carries_it(paper, field, fact):
    # (the tree-search ablation spans two rows: see the Paper2Video results checklist test above)
    assert not states(before(paper, field), *fact)
    assert states(checklist(paper, field), *fact)


def test_the_wrong_column_answer_does_not_count_as_the_ablation():
    # The recorded answer prints 2.85 and 2.73, but as HumanMade's design and coherence: mere numeric
    # co-occurrence is not the tree-search ablation.
    answer = before("paper2video", "results")
    assert "2.85" in answer and "2.73" in answer
    assert not states(answer, *TREE_SEARCH_ABLATION)
    assert states("Without tree search, design falls from 2.85 to 2.73 [E6].", *TREE_SEARCH_ABLATION)


# ─────────────────────────────────────────────
# Wiring: the checklist reaches every prompt, and no call is added
# ─────────────────────────────────────────────
def test_rows_checklist_reaches_the_initial_prompt_with_its_heading():
    evidence, primary = frozen("paper2video", "results")
    llm = StubLLM({"text": "PaperTalker scores 4.34 on content [E6]."})
    # the results plan's statements may ask for the one fact rewrite; the checklist itself adds no call
    sv2.answer_field("results", "q", "t", primary, evidence, llm, verify=True, fact_rewrite=False)
    assert len(llm.calls) == 1
    call = llm.calls[0]
    assert call["system"] == sv2.field_prompt("results", "q", "t", primary, evidence)[1]
    assert f"\n\n{sv2.CHECKLIST_HEADINGS['rows']}\n- [E6] HumanMade — " in call["prompt"]


def test_a_statement_plan_beside_the_rows_checklist_says_the_rows_come_first():
    evidence, primary = frozen("paper2video", "results")
    user, _, plan, _ = sv2.field_prompt("results", "q", "t", primary, evidence)
    assert any(f.claim and f.claim.kind == "statement" for f in plan)
    assert user.index(sv2.CHECKLIST_HEADINGS["rows"]) < user.index("FACT PLAN") < user.index(sv2.ROWS_FIRST)
    no_rows, _, _, _ = sv2.field_prompt("results", "q", "t", primary, evidence, fact_plan=False)
    assert sv2.ROWS_FIRST not in no_rows  # no plan: the CHECKLIST alone, as before


def test_checklist_and_contract_reach_the_number_repair_prompt():
    evidence, primary = frozen("attention", "architecture")
    llm = StubLLM({"text": ["It has 7777 layers [E6].", "The base model has 6 layers and d_model 512 [E6]."]})
    _, info = sv2.answer_field("architecture", "q", "t", primary, evidence, llm, verify=True, fact_rewrite=False)
    assert info["repaired"] and info["unsupported"] == [] and len(llm.calls) == 2
    first, repair = llm.calls
    assert repair["system"] == first["system"] == sv2.field_system("architecture")
    assert sv2.CHECKLIST_HEADINGS["config"] in repair["prompt"] and "base — N: 6" in repair["prompt"]


def test_no_checklist_heading_when_nothing_matches():
    evidence, primary = frozen("attention", "comparisons")  # its evidence holds no Table 2 rows
    llm = StubLLM({"text": "The excerpts do not cover the baselines' scores [E1]."})
    sv2.answer_field("comparisons", "q", "t", primary, evidence, llm, verify=False)
    assert "CHECKLIST" not in llm.calls[0]["prompt"] and "Never put values" in llm.calls[0]["system"]


# ─────────────────────────────────────────────
# Selection rules
# ─────────────────────────────────────────────
@pytest.mark.parametrize(
    "label, primary, expected",
    [
        ("PaperTalk GPT4.1", "PaperTalker", True),  # shortened first word
        ("Tiny (group: DeepSeek-OCR (end2end))", "DeepSeek-OCR", True),
        ("Transformer (big)", "Transformer", True),
        ("DeepSeek-VL2", "DeepSeek-OCR", False),  # a sibling model is a baseline
        ("Paper", "PaperTalker", False),  # too short to be a shortening
        ("Anything", "unknown", False),
        ("Anything", "", False),
    ],
)
def test_names_main_system(label, primary, expected):
    assert sv2._names_main_system(label, primary) is expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("The encoder has 6 layers.", True),
        ("We set N = 6 for both stacks.", True),
        ("base — N: 6; d_model: 512", True),
        ("It is about 380M in parameters.", True),
        ("A 2-layer module downsamples.", True),
        ("Multi-Head Attention as described in section 3.2.", False),
        ("Heads are shown in Figure 4.", False),
        ("The model works well.", False),
    ],
)
def test_states_a_size(text, expected):
    assert sv2._states_a_size(text) is expected


def test_rows_come_from_tables_only_and_graph_lines_are_skipped():
    ev = (
        "[E1] (4 Results, p.5) HumanMade — Score: 4.6\n\n"
        "[E2] table (4 Results, p.5) Table 1: Scores\nColumns: Method | Score\n"
        "HumanMade — Score: 4.6\nBaselineNet — Score: 2.0\nFooNet w/o Memory — Score: 3.1\nFooNet — Score: 3.8\n\n"
        "[G1] FooNet — Score: 3.8 | HumanMade — Score: 4.6"
    )
    assert sv2.evidence_checklist("results", ev, "FooNet").splitlines() == [
        "- [E2] HumanMade — Score: 4.6",
        "- [E2] FooNet w/o Memory — Score: 3.1",
        "- [E2] FooNet — Score: 3.8",
    ]


def test_config_skips_figures_and_keeps_sizes_from_text():
    ev = "[E1] figure (3, p.2) [ARCHITECTURE_DIAGRAM] 12 layers.\n\n[E2] (3 Model, p.3) The encoder has 12 layers."
    assert sv2.evidence_checklist("architecture", ev, "X") == "- [E2] The encoder has 12 layers."


def test_zero_width_spaces_in_citations_are_dropped():
    # gpt-oss output seen in the FYP-67 live run: "[\u200bE2]" escaped _CITE and survived citation stripping
    raw = "PaperTalker wins [\u200bE2][\u200bE5]\u200b\u200b. It is cheap 【E3†L1】."
    assert sv2._normalise_citations(raw) == "PaperTalker wins [E2][E5]. It is cheap [E3]."
    assert sv2._CITE.sub("", sv2._normalise_citations(raw)) == "PaperTalker wins. It is cheap."


# ─────────────────────────────────────────────
# Second round (2026-10-12): fixes for the first live run's errors, and length enforced in code
# ─────────────────────────────────────────────
@pytest.mark.parametrize("field", ["results", "comparisons"])
def test_rows_contracts_name_columns_as_written_and_keep_ablations_apart_from_baselines(field):
    sysmsg = " ".join(sv2.field_system(field).split())
    assert "Name each value by the column header the evidence gives it" in sysmsg
    assert "is an ablation, not a baseline" in sysmsg  # "w/o cursor" was called the strongest baseline
    assert "never call two different values comparable" in sysmsg  # 0.221 "comparable" to 0.148
    assert "state the values of its human or reference rows" in sysmsg  # HumanMade rows were skipped


@pytest.mark.parametrize("field", ["results", "comparisons", "architecture"])
def test_a_missing_reference_or_size_is_left_out_silently(field):
    sysmsg = " ".join(sv2.field_system(field).split())
    assert "without mentioning it" in sysmsg  # no filler "no human reference was reported" sentence


def test_architecture_keeps_the_evidence_symbol_names():
    assert "keeps that meaning" in " ".join(sv2.field_system("architecture").split())  # P_drop / epsilon_ls


@pytest.mark.parametrize(
    "field, words, sentences", [("architecture", 150, 6), ("results", 170, 7), ("comparisons", 170, 7)]
)
def test_writer_fields_carry_length_limits_that_match_their_prompt(field, words, sentences):
    spec = sv2.FIELD_CONTRACTS[field]
    assert (spec["max_words"], spec["max_sentences"]) == (words, sentences)
    assert f"at most {words} words" in spec["length"]


def test_the_recorded_over_long_architecture_answer_is_trimmed_to_whole_sentences():
    recorded = before("deepseek", "architecture")  # 186 words in the FYP-8 run
    fitted, dropped = sv2.fit_length("architecture", recorded)
    assert dropped >= 1 and sv2._words(fitted) <= 150 and recorded.startswith(fitted[:200])
    assert fitted.endswith((".", "]", ")"))
