"""
FYP-126: the length cap keeps planned facts, not the head of the answer. `trim_to_length` with a FACT
PLAN keeps the subset of whole sentences that states the most required facts within the limits; one
bounded rewrite-to-fit is asked for when required facts are still lost or never written. The
regression case replays the frozen DeepSeek training and architecture drafts with no LLM call.
"""

from __future__ import annotations

import json
from pathlib import Path

import fact_plan as fp
import summarize_v2 as sv2
from llm_client import LLMUnavailable
from tests.fixtures.fakes import StubLLM

FIXTURE = json.loads((Path(__file__).parents[1] / "fixtures" / "fact_trim_deepseek.json").read_text(encoding="utf-8"))

EVIDENCE = (
    "[E1] (3. Method > 3.3. Training > 3.3.1. Encoder Pretraining, p.4) Training runs in two stages. "
    "In this stage we use 20M pages of PDF data. We train for 3 epochs with a batch size of 512 and a learning "
    "rate of 1e-4.\n\n"
    "[E2] (3. Method > 3.3. Training > 3.3.2. Joint Tuning, p.4) We use 16 nodes (each with 8 H100 GPUs) and a "
    "learning rate of 2e-5."
)
PLAN = fp.build_plan("training", EVIDENCE, claims=False)  # built at import, before conftest pins the modes
FILLER = "The approach is described in detail in the method section of the paper, which explains its motivation clearly"
# A draft over 150 words whose tail holds the checklist facts: the head is padding and a hedge.
TAIL_DRAFT = " ".join(
    [
        "Training runs in two stages [E1].",
        *(f"{FILLER} {i} [E1]." for i in ("once", "twice", "again", "more", "still", "anew")),
        "The excerpts do not provide the exact sizes of the remaining data [E1].",
        "Stage one uses 20M pages of PDF data for 3 epochs with batch size 512 and learning rate 1e-4 [E1].",
        "Joint tuning uses 16 nodes with 8 H100 GPUs and learning rate 2e-5 [E2].",
    ]
)


def words(text: str) -> int:
    return sv2._words(text)


# ─────────────────────────────────────────────
# trim_to_length with a plan
# ─────────────────────────────────────────────
def test_the_cap_keeps_a_tail_that_holds_the_checklist_facts():
    assert words(TAIL_DRAFT) > 150
    head, _ = sv2.trim_to_length("training", TAIL_DRAFT)  # no plan: the old head-keeping cap
    assert "16 nodes" not in head and "20M pages" not in head
    kept, dropped = sv2.trim_to_length("training", TAIL_DRAFT, PLAN)
    assert words(kept) <= 150 and len(sv2._answer_sentences(kept)) <= 7
    assert "20M pages" in kept and "16 nodes" in kept and "two stages" in kept
    assert all("excerpts do not provide" not in s for s in sv2._answer_sentences(kept))
    assert dropped and all(s in TAIL_DRAFT for s in dropped)
    assert " ".join(sv2._answer_sentences(kept)) == kept  # kept in their original order
    rep = fp.coverage_report(
        PLAN, sv2._answer_sentences(TAIL_DRAFT), sv2._answer_sentences(kept), sv2._answer_sentences(kept)
    )
    assert rep["required"]["kept"] == [f.id for f in PLAN] and not rep["required"]["trimmed"]


def test_a_fitting_answer_and_a_field_without_limits_are_unchanged():
    short = "Training runs in two stages [E1]. It uses 20M pages of PDF data [E1]."
    assert sv2.trim_to_length("training", short, PLAN) == (short, [])
    assert sv2.trim_to_length("abstract", TAIL_DRAFT, PLAN) == (TAIL_DRAFT, [])


def test_a_number_cited_to_the_wrong_evidence_earns_nothing():
    wrong = TAIL_DRAFT.replace("2e-5 [E2]", "2e-5 [E1]")
    kept, _ = sv2.trim_to_length("training", wrong, PLAN)
    right, _ = sv2.trim_to_length("training", TAIL_DRAFT, PLAN)
    assert "16 nodes" in right  # with its own [E2] it is a planned fact
    assert "16 nodes" not in kept  # cited to E1, it is just another long sentence


def test_without_facts_the_earlier_sentences_win():
    sentences = [f"Sentence {i} {FILLER} [E1]." for i in range(10)]
    kept, _ = sv2.trim_to_length("training", " ".join(sentences), PLAN)
    assert kept == " ".join(sentences[: len(sv2._answer_sentences(kept))])


def test_long_answers_are_selected_greedily(monkeypatch):
    monkeypatch.setattr(sv2, "SELECT_MAX_SENTENCES", 3)
    kept, _ = sv2.trim_to_length("training", TAIL_DRAFT, PLAN)
    assert words(kept) <= 150 and "16 nodes" in kept and "20M pages" in kept


# ─────────────────────────────────────────────
# answer_field: the bounded rewrite-to-fit
# ─────────────────────────────────────────────
GOOD = (
    "Training runs in two stages [E1]. Stage one uses 20M pages of PDF data for 3 epochs, batch size 512 and "
    "learning rate 1e-4 [E1]. Joint tuning uses 16 nodes with 8 H100 GPUs and learning rate 2e-5 [E2]."
)
MISSING = "Training runs in two stages [E1]. Stage one uses 20M pages of PDF data [E1]."
PAD = f"{FILLER}, {FILLER}, {FILLER}, {FILLER}"
# Two long fact sentences that cannot both fit in 150 words: the cap must remove a required fact.
LONG = (
    "Training runs in two stages [E1]. "
    f"Stage one uses 20M pages of PDF data for 3 epochs, batch size 512 and learning rate 1e-4, as {PAD} [E1]. "
    f"Joint tuning uses 16 nodes with 8 H100 GPUs and learning rate 2e-5, as {PAD} [E2]."
)


def test_a_rewrite_that_keeps_more_required_facts_replaces_the_answer():
    assert words(LONG) > 150
    llm = StubLLM({"text": [LONG, GOOD]})
    answer, info = sv2.answer_field("training", "q", "t", "p", EVIDENCE, llm, verify=True)
    assert answer == GOOD and len(llm.calls) == 2
    rewrite = llm.calls[1]["prompt"]
    assert f"YOUR PREVIOUS ANSWER:\n{LONG}" in rewrite
    assert "so the length limit removes these required facts: F4 [E2] 16 nodes, 8 H100 GPUs" in rewrite
    assert "at most 150 words and 7 sentences" in rewrite and "FACT PLAN" in rewrite
    # FYP-133: every required fact gets its share of the limit in the prompt (150 words / 4 facts)
    assert "Word budget: 150 words for 4 required facts is about 37 words each" in rewrite
    assert info["fact_rewrite"] == {
        "trimmed": ["F4"],
        "never_written": [],
        "words_per_fact": 37,
        "required_written": [3, 4],
        "accepted": True,
    }
    assert [d["call"] for d in info["drafts"]] == ["initial", "fact_rewrite"]
    assert info["fact_coverage"]["required"]["kept"] == ["F1", "F2", "F3", "F4"]


def test_a_rewrite_that_is_no_better_is_recorded_and_dropped():
    llm = StubLLM({"text": [LONG, LONG]})
    answer, info = sv2.answer_field("training", "q", "t", "p", EVIDENCE, llm, verify=True)
    assert len(llm.calls) == 2 and "16 nodes" not in answer  # one bounded call, never a loop
    assert info["fact_rewrite"]["accepted"] is False
    assert info["drafts"][-1] == {"call": "fact_rewrite", "text": LONG, "trimmed_sentences": 1, "accepted": False}
    assert info["fact_coverage"]["required"]["trimmed"] == ["F4"]


def test_a_rewrite_with_an_unsupported_number_gives_only_its_sound_sentences():
    # Mined one sentence at a time (writer_contracts.md, "Rewrite gate"): the invented 77M never comes in.
    invented = GOOD.replace("Training runs in two stages [E1].", "Training runs in two stages on 77M pages [E1].")
    llm = StubLLM({"text": [LONG, invented]})
    answer, info = sv2.answer_field("training", "q", "t", "p", EVIDENCE, llm, verify=False)
    assert "77M" not in answer and not sv2.unsupported_numbers(answer, EVIDENCE)
    assert (
        answer.endswith("Joint tuning uses 16 nodes with 8 H100 GPUs and learning rate 2e-5 [E2].")
        and info["fact_rewrite"]["extended"] is True
    )


def test_never_written_facts_can_trigger_the_single_rewrite():
    llm = StubLLM({"text": [MISSING, GOOD]})
    answer, info = sv2.answer_field("training", "q", "t", "p", EVIDENCE, llm, verify=False)
    assert answer == GOOD and len(llm.calls) == 2
    assert info["fact_rewrite"]["never_written"] == ["F3", "F4"]
    assert info["fact_rewrite"]["trimmed"] == []
    assert info["fact_rewrite"]["accepted"] is True


def test_the_cap_trims_before_the_rewrite_is_considered():
    llm = StubLLM({"text": TAIL_DRAFT})
    answer, info = sv2.answer_field("training", "q", "t", "p", EVIDENCE, llm, verify=False)
    assert len(llm.calls) == 1 and "fact_rewrite" not in info  # the cap alone kept every fact
    (draft,) = info["drafts"]
    assert draft["call"] == "initial" and draft["text"] == TAIL_DRAFT
    assert draft["trimmed_sentences"] == info["trimmed_sentences"] > 0 and "16 nodes" in answer


def test_no_rewrite_when_disabled_the_writer_is_down_or_the_answer_is_an_error():
    llm = StubLLM({"text": LONG})
    _, info = sv2.answer_field("training", "q", "t", "p", EVIDENCE, llm, verify=False, fact_rewrite=False)
    assert len(llm.calls) == 1 and "fact_rewrite" not in info
    llm = StubLLM({"text": [LONG, LLMUnavailable("quota")]})
    _, info = sv2.answer_field("training", "q", "t", "p", EVIDENCE, llm, verify=False)
    assert info["fact_rewrite"]["error"] == "quota"
    llm = StubLLM({"text": "Error: x"})
    _, info = sv2.answer_field("training", "q", "t", "p", EVIDENCE, llm, verify=False)
    assert len(llm.calls) == 1 and "fact_rewrite" not in info


# ─────────────────────────────────────────────
# FYP-133: a rewrite that is still over the limits is combined with the draft it rewrote
# ─────────────────────────────────────────────
def sized(base: str, cite: str, n: int) -> str:
    """A sentence of exactly n words (citations not counted): `base`, padded with filler words."""
    return f"{base} {' '.join(['indeed'] * (n - words(base)))} {cite}.".replace("  ", " ")


STAGES = "Training runs in two stages"
STAGE_ONE = "Stage one uses 20M pages of PDF data for 3 epochs with batch size 512 and learning rate 1e-4"
JOINT = "Joint tuning uses 16 nodes with 8 H100 GPUs and learning rate 2e-5"
# The first answer cannot fit the settings of both stages in 150 words (6 + 70 + 85); the rewrite
# phrases stage one in more words (80) and the joint settings in fewer (70).
DRAFT = " ".join([f"{STAGES} [E1].", sized(STAGE_ONE, "[E1]", 70), sized(JOINT, "[E2]", 85)])
REWRITE = " ".join([f"{STAGES} [E1].", sized(STAGE_ONE, "[E1]", 80), sized(JOINT, "[E2]", 70)])


def test_a_rewrite_over_the_limit_is_combined_with_the_draft_it_rewrote():
    assert words(DRAFT) > 150 and words(REWRITE) > 150
    capped, _ = sv2.trim_to_length("training", REWRITE, PLAN)
    assert "16 nodes" not in capped  # on its own the rewrite loses the joint settings again
    llm = StubLLM({"text": [DRAFT, REWRITE]})
    answer, info = sv2.answer_field("training", "q", "t", "p", EVIDENCE, llm, verify=False)
    assert len(llm.calls) == 2  # still one rewrite call, the combination costs none
    assert words(answer) <= 150 and "16 nodes" in answer and "20M pages" in answer and "two stages" in answer
    # the stage-one sentence comes from the draft (70 words), the joint one from the rewrite (70 words)
    assert sized(STAGE_ONE, "[E1]", 70) in answer and sized(JOINT, "[E2]", 70) in answer
    assert sized(STAGE_ONE, "[E1]", 80) not in answer and sized(JOINT, "[E2]", 85) not in answer
    assert info["fact_rewrite"] == {
        "trimmed": ["F4"],
        "never_written": [],
        "words_per_fact": 37,
        "combined": True,
        "required_written": [3, 4],
        "accepted": True,
    }
    assert info["drafts"][-1] == {"call": "fact_rewrite", "text": REWRITE, "trimmed_sentences": 2, "combined": True}
    assert info["fact_coverage"]["required"]["kept"] == ["F1", "F2", "F3", "F4"]


def test_the_combination_orders_sentences_by_position_and_pools_a_repeated_sentence_once():
    first = f"{STAGES} [E1]."
    pool_draft = " ".join([first, sized(STAGE_ONE, "[E1]", 40), sized(JOINT, "[E2]", 40)])
    pool_rewrite = " ".join([first, sized(JOINT, "[E2]", 30), sized(STAGE_ONE, "[E1]", 30)])
    kept, left = sv2.combine_answers("training", pool_rewrite, pool_draft, PLAN)
    assert sv2._answer_sentences(kept)[0] == first and kept.count(first) == 1
    # both phrasings state the same facts: the shorter ones win, in the order of their relative position
    assert sized(JOINT, "[E2]", 30) in kept and sized(STAGE_ONE, "[E1]", 30) in kept
    assert kept.index(sized(JOINT, "[E2]", 30)) < kept.index(sized(STAGE_ONE, "[E1]", 30))
    assert sized(STAGE_ONE, "[E1]", 40) in left and sized(JOINT, "[E2]", 40) in left


def test_the_combination_is_not_used_when_it_states_no_more_required_facts():
    llm = StubLLM({"text": [LONG, LONG]})
    _, info = sv2.answer_field("training", "q", "t", "p", EVIDENCE, llm, verify=False)
    assert "combined" not in info["fact_rewrite"] and info["fact_rewrite"]["accepted"] is False
    assert "combined" not in info["drafts"][-1]


def test_an_evaluation_plan_has_no_length_cap_to_rewrite_for():
    evidence = "[E1] (4. Experiments > 4.1 Setup, p.5) We evaluate on the Alpha-Bench benchmark."
    llm = StubLLM({"text": "It is evaluated on Alpha-Bench [E1]."})
    answer, info = sv2.answer_field("evaluation", "q", "t", "p", evidence, llm, verify=False)
    assert len(llm.calls) == 1 and "fact_rewrite" not in info and answer.startswith("It is evaluated")
    assert info["fact_coverage"]["required"]["kept"] == ["F1"]


# ─────────────────────────────────────────────
# Regression: the frozen DeepSeek drafts (run 2026-10-14_233758_deepseek_18626), no LLM
# ─────────────────────────────────────────────
def replay(field: str) -> tuple[str, list[fp.PlannedFact], dict]:
    case = FIXTURE["fields"][field]
    draft = f"{case['saved_answer']} {case['trimmed_text']}"  # the run saved no draft; this rebuild is exact
    plan = fp.build_plan(field, case["evidence"])
    kept, _ = sv2.trim_to_length(field, draft, plan)
    rep = fp.coverage_report(
        plan, sv2._answer_sentences(draft), sv2._answer_sentences(kept), sv2._answer_sentences(kept)
    )
    return kept, plan, rep


def fact_with(plan: list[fp.PlannedFact], label: str) -> str:
    (fid,) = [f.id for f in plan if any(q.label == label for q in f.quantities)]
    return fid


def test_replay_reproduces_the_saved_answers_without_a_plan():
    for field, case in FIXTURE["fields"].items():
        draft = f"{case['saved_answer']} {case['trimmed_text']}"
        assert sv2.trim_to_length(field, draft)[0] == case["saved_answer"], field


def test_replay_training_keeps_the_implementation_facts_within_150_words(monkeypatch):
    monkeypatch.setenv("V2_SUMMARY_CONTRACT", "legacy")  # the FYP-126 replay ran under the fixed caps
    kept, plan, rep = replay("training")
    assert words(kept) <= 150
    for text in ("HAI-LLM", "20 nodes", "data parallelism 40", "global batch size of 640", "3e-5"):
        assert text in fp.normalise(kept), text
    for label in ("20 nodes", "batch size of 640", "learning rate of 3e-5", "batch size of 1280", "two stages"):
        assert fact_with(plan, label) in rep["required"]["kept"], label
    # the 160 words of stages + stage-1 + OCR 1.0 counts + stage-2 settings cannot all fit in whole
    # sentences: the OCR 1.0 counts are what the cap removes, and the record says so
    assert fact_with(plan, "30M pages") in rep["required"]["trimmed"]
    assert fact_with(plan, "2M pages") in rep["required"]["trimmed"]


def test_replay_architecture_cannot_recover_what_was_never_written(monkeypatch):
    monkeypatch.setenv("V2_SUMMARY_CONTRACT", "legacy")  # the FYP-126 replay ran under the fixed caps
    kept, plan, rep = replay("architecture")
    assert kept == FIXTURE["fields"]["architecture"]["saved_answer"]  # its tail holds no planned fact
    sizes = fact_with(plan, "80M (SAM-base)")
    assert rep["facts"][sizes]["status"] == "never_written"
    assert rep["facts"][sizes]["missing"] == ["380M in parameters", "80M (SAM-base)", "300M (CLIP-large)"]


def test_replay_training_through_answer_field_asks_one_rewrite_for_the_trimmed_counts(monkeypatch):
    monkeypatch.setenv("V2_SUMMARY_CONTRACT", "legacy")  # the FYP-126 replay ran under the fixed caps
    case = FIXTURE["fields"]["training"]
    draft = f"{case['saved_answer']} {case['trimmed_text']}"
    llm = StubLLM({"text": draft})  # the frozen draft, then the same text again as the "rewrite"
    answer, info = sv2.answer_field("training", "q", "t", "DeepSeek-OCR", case["evidence"], llm, verify=False)
    assert len(llm.calls) == 2 and words(answer) <= 150 and "3e-5" in fp.normalise(answer)
    rewrite = llm.calls[1]["prompt"]
    assert "so the length limit removes these required facts:" in rewrite and "30M pages" in rewrite
    assert info["fact_rewrite"]["accepted"] is False and info["fact_rewrite"]["trimmed"]
    assert info["drafts"][0] == {"call": "initial", "text": draft, "trimmed_sentences": 3}


def test_partial_required_facts_share_the_single_recovery_call():
    partial = GOOD.replace(" with 8 H100 GPUs", "")
    llm = StubLLM({"text": [partial, GOOD]})
    answer, info = sv2.answer_field("training", "q", "t", "p", EVIDENCE, llm, verify=False)
    assert answer == GOOD and len(llm.calls) == 2
    assert info["fact_rewrite"]["partial"] == ["F4"]


def test_never_written_recovery_keeps_original_when_writer_unavailable():
    llm = StubLLM({"text": [MISSING, LLMUnavailable("quota")]})
    answer, info = sv2.answer_field("training", "q", "t", "p", EVIDENCE, llm, verify=False)
    assert answer == MISSING and len(llm.calls) == 2
    assert info["fact_rewrite"]["error"] == "quota"


def test_recovery_rejects_new_misattribution_even_if_other_facts_improve():
    wrong = GOOD.replace(
        "20M pages of PDF data for 3 epochs, batch size 512 and learning rate 1e-4 [E1]",
        "20M pages of PDF data for 3 epochs, batch size 512 and learning rate 1e-4 [E2]",
    )
    llm = StubLLM({"text": [MISSING, wrong]})
    answer, info = sv2.answer_field("training", "q", "t", "p", EVIDENCE, llm, verify=False)
    # the misattributed sentence stays out; the rewrite's correctly cited sentence comes in
    assert answer == f"{MISSING} " + "Joint tuning uses 16 nodes with 8 H100 GPUs and learning rate 2e-5 [E2]."
    assert "1e-4 [E2]" not in answer and info["fact_rewrite"]["extended"] is True


def test_never_written_diagnostic_mode_records_gaps_without_calls():
    llm = StubLLM({"text": MISSING})
    answer, info = sv2.answer_field("training", "q", "t", "p", EVIDENCE, llm, verify=False, fact_rewrite=False)
    assert answer == MISSING and len(llm.calls) == 1
    assert info["fact_coverage"]["required"]["never_written"] == ["F3", "F4"]


def test_complete_valid_paraphrases_do_not_trigger_a_rewrite():
    paraphrase = GOOD.replace(
        "Joint tuning uses 16 nodes with 8 H100 GPUs and learning rate 2e-5",
        "Joint tuning runs on 16 nodes, each containing 8 H100 GPUs, at learning rate 2e-5",
    )
    llm = StubLLM({"text": paraphrase})
    answer, info = sv2.answer_field("training", "q", "t", "p", EVIDENCE, llm, verify=False)
    assert answer == paraphrase and len(llm.calls) == 1
    assert info["fact_coverage"]["required"]["kept"] == ["F1", "F2", "F3", "F4"]
    assert "fact_rewrite" not in info


def test_overlapping_trimmed_and_missing_gaps_use_one_recovery_call():
    overlapping = LONG.replace(" for 3 epochs, batch size 512 and learning rate 1e-4", "")
    llm = StubLLM({"text": [overlapping, GOOD]})
    answer, info = sv2.answer_field("training", "q", "t", "p", EVIDENCE, llm, verify=False)
    assert answer == GOOD and len(llm.calls) == 2
    assert info["fact_rewrite"]["trimmed"] == ["F2"]
    assert info["fact_rewrite"]["never_written"] == ["F3"]


def test_never_written_rewrite_with_no_improvement_is_rejected_once():
    llm = StubLLM({"text": [MISSING, MISSING]})
    answer, info = sv2.answer_field("training", "q", "t", "p", EVIDENCE, llm, verify=False)
    assert answer == MISSING and len(llm.calls) == 2
    assert info["fact_rewrite"]["accepted"] is False


def test_recovery_does_not_add_an_unsupported_quantity_with_a_supported_number():
    # The new 20M tokens repeats a numeric string from 20M pages; number-set checks alone accept it.
    invented = GOOD + " The sequence spans 20M tokens [E1]."
    llm = StubLLM({"text": [MISSING, invented]})
    answer, info = sv2.answer_field("training", "q", "t", "p", EVIDENCE, llm, verify=False)
    assert "20M tokens" not in answer and answer.startswith(MISSING)  # only the sound sentences come in
    assert "batch size 512" in answer and info["fact_rewrite"]["extended"] is True


def test_recovery_cannot_keep_an_overlong_first_sentence_even_when_cap_preserves_it():
    overlong = GOOD.replace(". Stage one", "; Encoder pretraining").replace(". Joint", "; joint").rstrip(".")
    overlong += " " + " ".join(["indeed"] * 160) + "."
    assert words(overlong) > 150
    assert fp.required_written(PLAN, sv2._answer_sentences(overlong)) == 4
    llm = StubLLM({"text": [MISSING, overlong]})
    answer, info = sv2.answer_field("training", "q", "t", "p", EVIDENCE, llm, verify=False)
    assert answer == MISSING and info["fact_rewrite"]["accepted"] is False
