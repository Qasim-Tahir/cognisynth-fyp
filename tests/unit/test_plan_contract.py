"""`plan/1` writer limits and the rewrite gate (docs/design/writer_contracts.md, "Plan-sized limits"):
caps sized from the FACT PLAN or the CHECKLIST, author notes kept out of the plan, provenance through any
passage that states a fact, plan ids stripped, and the rewrite gate that keeps what the answer states."""

from __future__ import annotations

import fact_plan as fp
import summarize_v2 as sv2
from tests.fixtures.fakes import StubLLM

EVIDENCE = (
    "[E1] (3. Method > 3.3. Training > 3.3.1. Encoder Pretraining, p.4) Training runs in two stages. "
    "In this stage we use 20M pages of PDF data. We train for 3 epochs with a batch size of 512 and a learning "
    "rate of 1e-4.\n\n"
    "[E2] (3. Method > 3.3. Training > 3.3.2. Joint Tuning, p.4) We use 16 nodes (each with 8 H100 GPUs) and a "
    "learning rate of 2e-5."
)
GOOD = (
    "Training runs in two stages [E1]. Stage one uses 20M pages of PDF data for 3 epochs, batch size 512 and "
    "learning rate 1e-4 [E1]. Joint tuning uses 16 nodes with 8 H100 GPUs and learning rate 2e-5 [E2]."
)
PAD = "The approach is described in detail in the method section of the paper, which explains its motivation"


# ── Limits ────────────────────────────────────────────────────────────────
def test_plan_limits_grow_with_the_facts_between_the_legacy_floor_and_the_ceiling(monkeypatch):
    monkeypatch.delenv("V2_SUMMARY_CONTRACT", raising=False)
    assert sv2.contract_version() == "plan/2"  # the default since Step 2.1 (2026-12-06)
    monkeypatch.setenv("V2_SUMMARY_CONTRACT", "plan/1")
    assert sv2.contract_version() == "plan/1"
    few, eleven, many = (sv2.field_contract("training", n) for n in (2, 11, 40))
    assert (few["max_words"], few["max_sentences"]) == (150, 7)  # never below the legacy caps
    assert (eleven["max_words"], eleven["max_sentences"]) == (40 + 18 * 11, 8)
    assert (many["max_words"], many["max_sentences"]) == (sv2.PLAN_MAX_WORDS, sv2.PLAN_MAX_SENTENCES)
    assert "Write 5-8 sentences of plain prose and at most 238 words" in eleven["length"]
    assert "at most 238 words" in sv2.field_system("training", eleven)
    assert sv2.field_contract("problem", 0) == {}  # a field without a contract has no limits without a plan
    free = sv2.field_contract("problem", 11)  # ... and FIELD_SYSTEM's 3-5 sentences, grown, with one
    assert (free["max_words"], free["max_sentences"]) == (40 + 18 * 11, 8)
    assert "Write 3-8 sentences of plain prose and at most 238 words" in sv2.field_system("problem", free)


def test_legacy_keeps_the_fixed_caps_and_a_bad_version_fails(monkeypatch):
    monkeypatch.setenv("V2_SUMMARY_CONTRACT", "legacy")
    assert sv2.field_contract("training", 11) is sv2.FIELD_CONTRACTS["training"]
    monkeypatch.setenv("V2_SUMMARY_CONTRACT", "plan/9")
    try:
        sv2.field_contract("training")
    except ValueError as e:
        assert "plan/1" in str(e)
    else:
        raise AssertionError("an unknown contract version must fail")


def test_writer_contract_counts_required_facts_else_checklist_values():
    plan = fp.build_plan("training", EVIDENCE)
    required = sum(f.priority == "required" for f in plan)
    assert sv2.writer_contract("training", plan)["items"] == required
    rows = "- [E6] Big — BLEU: 28.4; FLOPs: 2.3e19\n- [E6] Base — BLEU: 27.3\n- [E2] a sentence with 30M pages\n"
    assert sv2.writer_contract("comparisons", (), rows)["items"] == 4


def test_the_plan_sized_cap_keeps_a_fact_sentence_the_fixed_cap_cut(monkeypatch):
    plan = fp.build_plan("training", EVIDENCE)
    # every sentence states a planned fact; together they are over 150 words and under the sized cap
    long = GOOD.replace("2e-5 [E2].", f"2e-5, while {PAD}, {PAD}, {PAD}, {PAD}, {PAD}, {PAD} and {PAD} [E2].")
    spec = sv2.field_contract("training", 11)
    assert 150 < sv2._words(long) <= spec["max_words"]
    monkeypatch.setenv("V2_SUMMARY_CONTRACT", "legacy")
    legacy, cut = sv2.trim_to_length("training", long, plan)
    monkeypatch.setenv("V2_SUMMARY_CONTRACT", "plan/1")
    sized, none = sv2.trim_to_length("training", long, plan, spec)
    assert cut and "16 nodes" not in legacy
    assert sized == long and none == []


# ── Plan and citations ────────────────────────────────────────────────────
def test_an_author_note_gives_no_plan_facts():
    note = (
        "[E1] (Abstract, p.1) *Equal contribution. Listing order is random. Ashish evaluated 4 model variants "
        "on 8 GPUs.\n\n"
        + EVIDENCE.replace("[E1]", "[E2]", 1).replace(
            "[E2] (3. Method > 3.3. Training > 3.3.2", "[E3] (3. Method > 3.3. Training > 3.3.2"
        )
    )
    plan = fp.build_plan("training", note)
    assert plan and all(f.eid != "E1" and "E1" not in f.also for f in plan)


def test_any_passage_that_states_the_fact_is_its_provenance():
    ev = EVIDENCE + "\n\n[E3] (4. Experiments > Setup, p.6) As before, we use 16 nodes (each with 8 H100 GPUs)."
    plan = fp.build_plan("training", ev)
    hardware = next(f for f in plan if any(q.unit == "node" for q in f.quantities))
    assert "E3" in hardware.eids
    check = fp.check_fact(hardware, ["Joint tuning uses 16 nodes with 8 H100 GPUs [E3]."], fp.plan_stages(plan))
    assert not any(i.startswith("provenance") for i in check.issues)


def test_plan_ids_copied_as_citations_are_removed():
    assert sv2._normalise_citations("Beam size 4 [E7][F2]. Done [F1, F3].") == "Beam size 4 [E7]. Done."


# ── Rewrite gate ──────────────────────────────────────────────────────────
def test_extend_answer_keeps_every_sentence_and_adds_only_new_facts():
    plan = fp.build_plan("training", EVIDENCE)
    spec = sv2.field_contract("training", 11)
    kept = "Training runs in two stages [E1]. Stage one uses 20M pages of PDF data for 3 epochs [E1]."
    rewrite = (
        "Training proceeds in two stages [E1]. "  # a restatement: nothing new
        "Joint tuning uses 16 nodes with 8 H100 GPUs and learning rate 2e-5 [E2]."
    )
    merged, left = sv2.extend_answer(kept, rewrite, plan, spec)
    assert merged == f"{kept} Joint tuning uses 16 nodes with 8 H100 GPUs and learning rate 2e-5 [E2]."
    assert left == ["Training proceeds in two stages [E1]."]
    tight = {**spec, "max_words": sv2._words(kept)}
    assert sv2.extend_answer(kept, rewrite, plan, tight)[0] == kept  # nothing fits: the answer is unchanged


def test_a_rewrite_that_drops_a_stated_value_only_extends_the_answer():
    ev = EVIDENCE.replace("of PDF data.", "of PDF data from 4 sources.")
    kept = "Training runs in two stages [E1]. Stage one uses 20M pages of PDF data from 4 sources [E1]."
    # the rewrite adds the joint-tuning facts but loses the 20M pages
    rewrite = (
        "Training runs in two stages [E1]. Stage one trains for 3 epochs with batch size 512 and learning rate "
        "1e-4 [E1]. Joint tuning uses 16 nodes with 8 H100 GPUs and learning rate 2e-5 [E2]."
    )
    llm = StubLLM({"text": [kept, rewrite]})
    answer, info = sv2.answer_field("training", "q", "t", "p", ev, llm, verify=False)
    assert answer.startswith(kept) and "16 nodes" in answer and "20M pages" in answer
    assert info["fact_rewrite"]["accepted"] is True and info["fact_rewrite"]["extended"] is True


def test_a_rewrite_with_one_wrong_number_is_mined_one_sentence_at_a_time():
    kept = "Training runs in two stages [E1]."
    rewrite = (
        "Training runs in two stages [E1]. Stage one trains for 3 epochs with batch size 999 [E1]. "
        "Joint tuning uses 16 nodes with 8 H100 GPUs and learning rate 2e-5 [E2]."
    )
    answer, info = sv2.answer_field(
        "training", "q", "t", "p", EVIDENCE, StubLLM({"text": [kept, rewrite]}), verify=False
    )
    assert "16 nodes" in answer and "999" not in answer  # the wrong batch size stays out, the rest comes in
    assert info["fact_rewrite"]["accepted"] is True and info["fact_rewrite"]["extended"] is True


def test_a_number_problem_the_kept_answer_already_has_does_not_block_the_rewrite():
    kept = "Training runs in two stages [E1]. Stage one uses 20M pages of PDF data for 37 epochs [E1]."
    rewrite = f"{kept} Joint tuning uses 16 nodes with 8 H100 GPUs and learning rate 2e-5 [E2]."
    answer, info = sv2.answer_field(
        "training", "q", "t", "p", EVIDENCE, StubLLM({"text": [kept, rewrite]}), verify=False
    )
    assert "16 nodes" in answer and info["fact_rewrite"]["accepted"] is True
    assert "rejected" not in info["fact_rewrite"]


def test_the_rewrite_gate_uses_the_answers_own_limits():
    # a statement plan beside table rows: the answer is sized for both, and so is the rewrite it is asked for
    ev = (
        "[E1] (5 Results, p.6) Zephyr outperforms the strongest translation baseline by 2.0 BLEU.\n\n"
        "[E2] (5 Results, p.6) Table 2: BLEU. | Model | BLEU |\n| Zephyr | 28.4 |\n| Base | 27.3 |"
    )
    plan = fp.build_plan("results", ev, "Zephyr")
    rows = "".join(f"- [E2] {m} — BLEU: 28.4; ROUGE: 41.0; F1: 91.7; Cost: 2.3\n" for m in ("Zephyr", "Base", "Big"))
    spec = sv2.writer_contract("results", plan, rows)
    assert spec["max_words"] > sv2.writer_contract("results", plan)["max_words"]
    llm = StubLLM({"text": "Zephyr reaches 28.4 BLEU [E2]."})
    sv2._rewrite_to_fit(
        "results",
        plan,
        "u",
        "s",
        llm,
        ev,
        "Zephyr is good [E2].",
        "Zephyr is good [E2].",
        lambda text, call, chosen=None, *, res: text,
        {"drafts": []},
        spec=spec,
    )
    assert f"at most {spec['max_words']} words" in llm.calls[0]["prompt"]


def test_a_kept_sentence_gives_way_only_to_a_fuller_restatement_without_a_number():
    ev = (
        "[E1] (1 Introduction, p.1) Zephyr is a new encoder for long sequences.\n\n"
        "[E2] (2 Background, p.2) Convolutional models need a number of operations that grows linearly with the "
        "distance between positions. In the Zephyr this is reduced to a constant number of operations, at the "
        "cost of reduced effective resolution."
    )
    plan = fp.build_plan("approach", ev, "Zephyr")
    spec = {"max_words": 200, "max_sentences": 2}
    intro = "Zephyr is a new encoder for long sequences [E1]."
    said = "Convolutional models need operations that grow with distance [E2]."
    fuller = (
        "Unlike convolutional models, whose operations grow with distance, Zephyr needs a constant number of "
        "operations at the cost of reduced effective resolution [E2]."
    )
    merged, left = sv2.extend_answer(f"{intro} {said}", fuller, plan, spec)
    assert merged == f"{intro} {fuller}" and left == [said]  # restated in full, with the planned fact
    # a sentence with a number of its own, or one the new sentence does not restate, is never taken out
    counted = said.replace("need operations", "need 12 operations")
    assert sv2.extend_answer(f"{intro} {counted}", fuller, plan, spec)[0] == f"{intro} {counted}"
    other = "Zephyr was trained on a large web corpus [E1]."
    assert sv2.extend_answer(f"{intro} {other}", fuller, plan, spec)[0] == f"{intro} {other}"


def test_comparisons_contract_asks_for_variants():
    assert "Variants of the main system" in sv2.FIELD_CONTRACTS["comparisons"]["contract"]
