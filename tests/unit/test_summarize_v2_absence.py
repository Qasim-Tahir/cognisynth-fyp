"""
The absence rule (2026-11-16, docs/design/summary_fact_recall_analysis.md → G3). FIELD_SYSTEM told the
writer to say what the excerpts do not cover. On five benchmark papers 16 of the 29 statements the judge
marked unsupported were such sentences, false ones ("do not cover the training stages" beside a Training
section), and whole fields were refusals. Under `plan/1` the prompt asks for no such sentence and the
answer loses the ones that only say what the excerpts lack. `legacy` and `shared-190/1` are unchanged.
"""

from __future__ import annotations

import pytest

import fact_plan as fp
import summarize_v2 as sv2
from tests.fixtures.fakes import StubLLM

OLD_RULE = "say that the excerpts do not cover it"
OLD_CONTRACT_RULE = "say the excerpts do not cover it"


# ─────────────────────────────────────────────
# The prompt
# ─────────────────────────────────────────────
@pytest.mark.parametrize("field", list(sv2.SUMMARY_SCHEMA))
def test_plan_contract_prompt_asks_for_no_sentence_about_what_the_excerpts_lack(field):
    sysmsg = " ".join(sv2.field_system(field).split())
    assert OLD_RULE not in sysmsg and OLD_CONTRACT_RULE not in sysmsg
    assert "write no sentence about what the excerpts lack" in sysmsg
    # the grounding rules stay
    for rule in ("using ONLY the evidence", "never claim the paper itself lacks it", "never guess"):
        assert rule in sysmsg


@pytest.mark.parametrize("field", ["training", "evaluation"])
def test_plan_contract_leaves_a_missing_part_out_without_mentioning_it(field):
    sysmsg = " ".join(sv2.field_system(field).split())
    assert "If the evidence leaves one of the three out, leave it out without mentioning it" in sysmsg
    assert "never fill the gap with a guess" in sysmsg


@pytest.mark.parametrize("field", ["abstract", "training", "evaluation"])
def test_legacy_contract_keeps_the_recorded_prompt(monkeypatch, field):
    monkeypatch.setenv("V2_SUMMARY_CONTRACT", "legacy")
    sysmsg = sv2.field_system(field)
    assert OLD_RULE in sysmsg and "write no sentence about what the excerpts lack" not in sysmsg
    if field == "abstract":
        assert sysmsg == sv2.FIELD_SYSTEM


def test_shared_contract_keeps_its_own_wording(monkeypatch):
    monkeypatch.setenv("V2_SUMMARY_CONTRACT", "shared-190/1")
    sysmsg = sv2.field_system("training")
    assert "Do not spend words on optional absent details" in sysmsg
    assert "write no sentence about what the excerpts lack" not in sysmsg


def test_plan_prompt_no_longer_asks_to_say_a_part_is_not_covered():
    evidence = "[E1] text (p.7) 5.3 Optimizer\nWe used the Adam optimizer with β1 = 0.9 and warmup_steps = 4000."
    plan = fp.build_plan("training", evidence, "Transformer")
    assert plan
    prompt = fp.plan_prompt(plan)
    assert "say a part is not covered" not in prompt
    assert "remarks about what the excerpts do not cover" in prompt  # still listed among what to leave out


# ─────────────────────────────────────────────
# Which sentences only say what the excerpts lack
# ─────────────────────────────────────────────
@pytest.mark.parametrize(
    "sentence, absence_only",
    [
        # saved runs (2026-11-13 benchmark, 2026-11-15 live): removed
        ("The excerpts do not cover trade-offs regarding cost, tokens, speed, or size.", True),
        ("The provided excerpts do not cover the training procedure, optimizers, learning rates, or epochs.", True),
        ("The excerpts also do not mention the optimizer type or hardware configuration.", True),
        ("Furthermore, the excerpts do not cover additional details beyond these specific tasks and metrics.", True),
        ("Similarly, the provided text does not contain information about how the approach differs.", True),
        ("The provided evidence does not contain information about the training procedure.", True),
        ("The provided passages do not mention the optimizer or the hardware.", True),
        ("The excerpts do not cover the research gap, as they only describe the labor-intensive nature of it.", True),
        ("The excerpts do not provide default configuration sizes [E3].", True),
        # a finding rides on the sentence: kept
        ("The excerpts do not cover the training stages, but they specify the AdamW optimizer [E3].", False),
        ("The excerpts do not cover open problems beyond noting that the mechanism is far from clear [E9].", False),
        ("The excerpts do not list limitations, though they note a reduced effective resolution [E4].", False),
        # statements about the paper or its system: findings, never removed
        ("The paper does not use pre-training; FooNet learns from scratch [E1].", False),
        ("The text encoder does not include a decoder [E2].", False),
        ("The context does not include retrieved documents in the closed-book setting [E5].", False),
        ("The evidence does not support the low-rank hypothesis for every task [E6].", False),
        ("FooNet reaches 97.3% [E1].", False),
        # "evidence" and "passages" are a retrieval paper's own words: without "provided" they are findings
        ("The evidence does not provide any quantitative trade-off information such as cost.", False),
        ("The retrieved passages do not contain the answer, so the generator hallucinates [E3].", False),
        ("The passages do not include the gold answer for many questions [E2].", False),
        # a sentence that states a value is never removed, whatever its subject
        (
            "The retrieved passages do not contain the answer in 31% of cases, so the generator hallucinates [E3].",
            False,
        ),
        ("The provided evidence does not contain the gold answer for 31% of the questions [E4].", False),
        ("The excerpts do not cover results beyond the 512 tokens setting [E2].", False),
    ],
)
def test_absence_only(sentence, absence_only):
    assert sv2.absence_only(sentence) is absence_only


def test_drop_absence_sentences_keeps_the_findings_and_reports_what_went():
    answer = (
        "FooNet reaches 97.3% [E1]. The excerpts do not cover its training. "
        "It is trained on 30M pages [E2]. The provided excerpts do not cover cost, tokens, speed, or size."
    )
    kept, removed = sv2.drop_absence_sentences(answer)
    assert kept == "FooNet reaches 97.3% [E1]. It is trained on 30M pages [E2]."
    assert removed == [
        "The excerpts do not cover its training.",
        "The provided excerpts do not cover cost, tokens, speed, or size.",
    ]


def test_drop_absence_sentences_leaves_an_answer_that_is_nothing_else():
    # a refusal is the refusal retry's business; an empty field would hide it
    answer = "The excerpts do not cover the core idea. Similarly, the provided text does not contain the differences."
    assert sv2.drop_absence_sentences(answer) == (answer, [])
    assert sv2.drop_absence_sentences("FooNet reaches 97.3% [E1].") == ("FooNet reaches 97.3% [E1].", [])
    assert sv2.drop_absence_sentences("") == ("", [])


# ─────────────────────────────────────────────
# In the answer
# ─────────────────────────────────────────────
def test_answer_field_removes_absence_only_sentences_and_records_them():
    llm = StubLLM({"text": "FooNet reaches 97.3% [E1]. The excerpts do not cover the training hardware."})
    answer, info = sv2.answer_field("abstract", "q", "t", "p", "[E1] FooNet reaches 97.3%", llm, verify=True)
    assert answer == "FooNet reaches 97.3% [E1]."
    assert info["absence_removed"] == ["The excerpts do not cover the training hardware."]
    assert info["contract"]["sentences"] == 1 and len(llm.calls) == 1


def test_answer_field_keeps_an_absence_sentence_under_the_legacy_contract(monkeypatch):
    monkeypatch.setenv("V2_SUMMARY_CONTRACT", "legacy")
    llm = StubLLM({"text": "FooNet reaches 97.3% [E1]. The excerpts do not cover the training hardware."})
    answer, info = sv2.answer_field("abstract", "q", "t", "p", "[E1] FooNet reaches 97.3%", llm, verify=True)
    assert answer == "FooNet reaches 97.3% [E1]. The excerpts do not cover the training hardware."
    assert "absence_removed" not in info


def test_answer_field_records_nothing_when_no_sentence_is_removed():
    llm = StubLLM({"text": "FooNet reaches 97.3% [E1]."})
    _, info = sv2.answer_field("abstract", "q", "t", "p", "[E1] FooNet reaches 97.3%", llm, verify=True)
    assert "absence_removed" not in info


def test_refusal_retry_under_the_plan_contract_does_not_ask_for_a_closing_absence_sentence():
    llm = StubLLM({"text": ["The excerpts do not cover the contributions.", "FooNet adds low-rank updates [E1]."]})
    sv2.answer_field("contributions", "q", "t", "p", "[E1] low-rank 97.3", llm, verify=True)
    retry = llm.calls[1]["prompt"]
    assert "Do not open with what the excerpts lack" in retry
    assert "say so in one short final sentence" not in retry and "leave out what they do not state" in retry


def test_a_retrieval_papers_finding_about_its_passages_is_kept():
    finding = "The retrieved passages do not contain the answer in 31% of cases, so the generator hallucinates [E3]."
    answer = f"FooRAG is evaluated on four open-domain tasks [E1]. {finding} The excerpts do not cover the optimizer."
    kept, removed = sv2.drop_absence_sentences(answer)
    assert finding in kept
    assert removed == ["The excerpts do not cover the optimizer."]
