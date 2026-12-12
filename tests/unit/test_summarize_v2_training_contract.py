"""
The training answer contract (FYP-35): the system prompt a field is answered with, the evidence-derived
CHECKLIST, and that both reach the initial, number-repair and row-repair prompts. The LLM is a StubLLM;
the frozen evidence is the recorded run's selection (tests/fixtures/summary_replay_ocr.json).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import summarize_v2 as sv2
from doc_utils import UNVERIFIED_MARK
from tests.fixtures.fakes import StubLLM

REPLAY = json.loads((Path(__file__).parent.parent / "fixtures" / "summary_replay_ocr.json").read_text())
TRAINING = REPLAY["training"]
BY_ID = {c["id"]: c for c in REPLAY["corpus_chunks"]}


def frozen_evidence(ids: list[str]) -> str:
    chunks = [
        {"id": i, "text": BY_ID[i]["text"], "section": BY_ID[i]["section"], "page": "p.1", "type": "text"} for i in ids
    ]
    return sv2.build_evidence(chunks, [], [])[0]


# the evidence FYP-34's packing keeps for the recorded training example
EVIDENCE = frozen_evidence(TRAINING["chosen_after"])
QUESTION = sv2.SUMMARY_SCHEMA["training"]
# facts the frozen evidence supports and a good training answer needs (format-agnostic patterns)
REQUIRED = {
    "language split 25M": re.compile(r"25\s?M", re.I),
    "other languages 5M": re.compile(r"\b5\s?M\b", re.I),
    "flywheel 600K examples": re.compile(r"600\s?K", re.I),
    "mixture 70/20/10": re.compile(r"70\s?%.*20\s?%.*10\s?%", re.S),
    "sequence length 8192": re.compile(r"8192"),
}


def retained(text: str) -> list[str]:
    return [name for name, pat in REQUIRED.items() if pat.search(text)]


# ─────────────────────────────────────────────
# The prompt
# ─────────────────────────────────────────────
def test_training_system_prompt_replaces_the_length_rule_and_keeps_the_grounding_rules(monkeypatch):
    monkeypatch.setenv("V2_SUMMARY_CONTRACT", "legacy")  # the fixed 150-word cap
    sysmsg = sv2.field_system("training")
    assert "3-5 sentences" not in sysmsg and "at most 150 words" in sysmsg
    for rule in ("using ONLY the evidence", "End every sentence with the ids", "never claim the paper itself lacks it"):
        assert rule in sysmsg
    assert "procedure" in sysmsg and "mixture" in sysmsg and "sequence length" in sysmsg
    assert "Do not describe the model architecture again" in sysmsg
    assert "say the excerpts do not cover it" in sysmsg


@pytest.mark.parametrize("field", [f for f in sv2.SUMMARY_SCHEMA if f not in sv2.FIELD_CONTRACTS] + ["unknown"])
def test_other_fields_keep_the_shared_prompt_and_no_checklist(field, monkeypatch):
    # plan/1 changes only the absence rule of the shared prompt; legacy is FIELD_SYSTEM as recorded
    shared = sv2.field_system(field)
    assert shared == sv2.FIELD_SYSTEM.replace(
        "If it does not cover part of the question,\n  say that the excerpts do not cover it",
        "Answer from what it states and leave out\n  what it does not: write no sentence about what the excerpts "
        "lack. Only when nothing in it answers the\n  question, say so in one sentence",
    )
    assert shared != sv2.FIELD_SYSTEM and "Write 3-5 sentences of plain prose" in shared
    assert sv2.evidence_checklist(field, EVIDENCE) == ""
    monkeypatch.setenv("V2_SUMMARY_CONTRACT", "legacy")
    assert sv2.field_system(field) == sv2.FIELD_SYSTEM


def test_the_checklist_is_selected_from_the_evidence_only():
    checklist = sv2.evidence_checklist("training", EVIDENCE)
    lines = checklist.splitlines()
    assert 0 < len(lines) <= sv2.CHECKLIST_MAX and all(re.match(r"- \[E\d+\] ", ln) for ln in lines)
    for ln in lines:  # every item is a verbatim piece of the evidence
        assert re.sub(r"^- \[E\d+\] ", "", ln)[:60] in EVIDENCE.replace("\n", " ")
    assert set(retained(checklist)) >= {"language split 25M", "other languages 5M", "flywheel 600K examples"}
    assert sv2.evidence_checklist("training", "[E1] (Intro, p.1) We study things.") == ""


def test_a_checklist_item_keeps_its_own_evidence_id():
    ev = "[E1] (3 Data, p.1) We collect 30M pages.\n\n[E2] (3 Data, p.2) Fine labels cover 2M pages each."
    assert sv2.evidence_checklist("training", ev).splitlines() == [
        "- [E1] We collect 30M pages.",
        "- [E2] Fine labels cover 2M pages each.",
    ]


def test_graph_lines_and_figures_without_counts_are_skipped():
    ev = "[E1] figure (3, p.1) [DATASET_SAMPLE] Samples.\n\n[G1] Model — trained on: 30M pages"
    assert sv2.evidence_checklist("training", ev) == ""


# ─────────────────────────────────────────────
# The contract reaches every prompt
# ─────────────────────────────────────────────
def test_contract_and_checklist_reach_the_initial_prompt():
    llm = StubLLM({"text": "It trains in two stages [E4]."})
    sv2.answer_field("training", QUESTION, "OCR paper", "OCR", EVIDENCE, llm, verify=False)
    call = llm.calls[0]
    assert (
        call["system"] == sv2.field_prompt("training", QUESTION, "OCR paper", "OCR", EVIDENCE)[1]
        and call["max_tokens"] == sv2.FIELD_MAX_TOKENS
    )
    assert call["prompt"].startswith(
        f"Paper: OCR paper\nLikely main model/system (auto-detected): OCR\nQuestion: {QUESTION}"
    )
    assert f"EVIDENCE\n{EVIDENCE}" in call["prompt"] and "\n\nCHECKLIST" in call["prompt"]


def test_contract_reaches_the_number_repair_prompt():
    llm = StubLLM({"text": ["It used 77M invented pages [E1].", "It used 30M pages [E4]."]})
    # the FYP-126 fact rewrite would take the second reply; it has its own tests (test_fact_trim.py)
    answer, info = sv2.answer_field("training", QUESTION, "t", "p", EVIDENCE, llm, verify=True, fact_rewrite=False)
    assert info["repaired"] and info["unsupported"] == [] and "77M" not in answer
    first, repair = llm.calls
    assert (
        repair["system"] == first["system"] == sv2.field_prompt("training", QUESTION, "OCR paper", "OCR", EVIDENCE)[1]
    )
    assert "CHECKLIST" in repair["prompt"] and "do not appear in the evidence: 77" in repair["prompt"]


TABLE = (
    "[E1] table (4 Training, p.9) Table 3: Runs\nColumns: Model | Steps | Loss\n"
    "Small — Steps: 100; Loss: 0.221\nLarge — Steps: 400; Loss: 0.138\n\n"
    "[E2] (3 Data, p.2) We use 30M pages."
)


def test_contract_reaches_the_row_repair_prompt():
    writer = StubLLM({"text": "With only 100 steps it reaches 0.138 loss [E1]."})
    checker = StubLLM({"RowVerdicts": sv2.RowVerdicts(verdicts=[])})
    _, info = sv2.answer_field("training", QUESTION, "t", "p", TABLE, writer, verify=True, checker=checker)
    assert info["row_repaired"]
    systems = {c["system"] for c in writer.calls}
    assert systems == {sv2.field_prompt("training", QUESTION, "t", "p", TABLE)[1]} and len(writer.calls) == 2
    assert all("CHECKLIST" in c["prompt"] for c in writer.calls)


def test_other_fields_prompts_are_unchanged():
    llm = StubLLM({"text": "FooNet reaches 97.3% [E1]."})
    sv2.answer_field("abstract", "q", "t", "p", "[E1] 97.3% on 30M pages", llm, verify=False)
    assert llm.calls[0]["system"] == sv2.field_system("abstract") and "CHECKLIST" not in llm.calls[0]["prompt"]
    assert "using ONLY the evidence" in llm.calls[0]["system"] and "3-5 sentences" in llm.calls[0]["system"]


# ─────────────────────────────────────────────
# Missing evidence stays qualified; invented counts stay flagged
# ─────────────────────────────────────────────
def test_evidence_without_counts_gets_the_contract_but_no_checklist():
    ev = frozen_evidence(["chunk_00024"])  # the decoder passage: architecture only
    llm = StubLLM({"text": "The excerpts do not cover the training data [E1]."})
    answer, info = sv2.answer_field("training", QUESTION, "t", "p", ev, llm, verify=True)
    assert "CHECKLIST" not in llm.calls[0]["prompt"]
    assert "leave it out without mentioning it" in llm.calls[0]["system"]  # plan/1: no absence sentence asked for
    # an answer that is nothing but the absence sentence is kept whole (the refusal retry's case)
    assert answer == "The excerpts do not cover the training data [E1]." and info["unsupported"] == []


def test_an_invented_count_that_survives_repair_is_still_marked():
    ev = frozen_evidence(["chunk_00024"])
    llm = StubLLM({"text": "It trains on 90M invented pages [E1]."})
    answer, info = sv2.answer_field("training", QUESTION, "t", "p", ev, llm, verify=True)
    assert f"90M{UNVERIFIED_MARK}" in answer or f"90{UNVERIFIED_MARK}" in answer
    assert info["unsupported_kept"]


# ─────────────────────────────────────────────
# Fixed-evidence before / after (docs/design/training_contract.md)
# ─────────────────────────────────────────────
def test_fixed_evidence_comparison_recorded_answer_vs_new_prompt(monkeypatch):
    monkeypatch.setenv("V2_SUMMARY_CONTRACT", "legacy")  # the prompt the comparison was recorded with
    before = TRAINING["answer_before"]
    assert len(before.split()) > 200  # the recorded answer: far over any compact budget
    assert not {"language split 25M", "other languages 5M", "flywheel 600K examples"} & set(retained(before))
    # what the new prompt hands the writer for the same chunks
    prompt_facts = set(retained(sv2.evidence_checklist("training", EVIDENCE)))
    assert {"language split 25M", "other languages 5M", "flywheel 600K examples"} <= prompt_facts
    assert "at most 150 words" in sv2.field_system("training")


# ─────────────────────────────────────────────
# Length is enforced in code (fit_length), not only asked for in the prompt
# ─────────────────────────────────────────────
def test_sentences_split_without_breaking_decimals_abbreviations_or_citations():
    text = "It scores 0.842 on detail, e.g. Wan2.2 scores 0.251 [E2]. Training took 3.5 days [E4][G1]. Done."
    assert sv2._answer_sentences(text) == [
        "It scores 0.842 on detail, e.g. Wan2.2 scores 0.251 [E2].",
        "Training took 3.5 days [E4][G1].",
        "Done.",
    ]


def test_fit_length_keeps_whole_sentences_in_order_within_the_word_cap():
    spec = sv2.FIELD_CONTRACTS["training"]
    sentence = "Word " + " ".join(["word"] * 39) + " [E1]."
    answer = " ".join([sentence] * 5)  # 200 words, 5 sentences
    fitted, dropped = sv2.fit_length("training", answer)
    assert dropped == 2 and fitted == " ".join([sentence] * 3)
    assert sv2._words(fitted) <= spec["max_words"]


def test_fit_length_caps_sentence_count_and_always_keeps_the_first_sentence():
    short = " ".join(f"S{i} [E1]." for i in range(10))
    fitted, dropped = sv2.fit_length("training", short)
    assert dropped == 10 - sv2.FIELD_CONTRACTS["training"]["max_sentences"]
    long_first = " ".join(["word"] * 400) + " [E1]. Second [E1]."
    fitted, dropped = sv2.fit_length("training", long_first)
    assert fitted.startswith("word") and dropped == 1


def test_fit_length_leaves_other_fields_and_errors_alone():
    long = " ".join(["word"] * 400) + "."
    assert sv2.fit_length("abstract", long) == (long, 0)
    assert sv2.fit_length("training", "Error: could not generate answer.") == ("Error: could not generate answer.", 0)


def test_answer_field_trims_an_over_long_answer_without_another_call():
    over = " ".join(["The model trains in stages on 30M pages [E4]."] * 30)
    llm = StubLLM({"text": over})
    answer, info = sv2.answer_field("training", QUESTION, "t", "p", EVIDENCE, llm, verify=True, fact_rewrite=False)
    assert len(llm.calls) == 1 and info["trimmed_sentences"] > 0
    assert sv2._words(answer) <= sv2.FIELD_CONTRACTS["training"]["max_words"]


def test_training_contract_separates_inference_settings():
    assert "apart from inference or generation settings" in sv2.field_system("training")
