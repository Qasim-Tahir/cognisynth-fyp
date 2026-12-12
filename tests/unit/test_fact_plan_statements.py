"""Statement facts (docs/design/fact_plan.md "Statements", 2026-11-15): the point an evidence sentence makes
(a limitation, the core idea, how a mechanism is computed, an outcome, what a variant changes) becomes a
planned fact for problem, approach, results, comparisons and architecture, checked by the sentence's rarest
key words. No LLM, no ground truth: synthetic evidence only."""

from __future__ import annotations

import fact_plan as fp
import summarize_v2 as sv2

EVIDENCE = (
    "[E1] (Front Matter, p.1) Permission is granted to reproduce the tables, which is difficult to obtain.\n\n"
    "[E2] (1 Introduction, p.1) Recurrent encoders process tokens one at a time. This inherently sequential "
    "nature precludes parallelization within training examples, which becomes critical at longer lengths.\n\n"
    "[E3] (2 Background, p.2) Convolutional models need a number of operations that grows linearly with the "
    "distance between positions. In the Zephyr this is reduced to a constant number of operations, at the cost "
    "of reduced effective resolution.\n\n"
    "[E4] (3 Method > 3.2 Gating, p.3) We compute the gate from the pooled keys, divide it by the temperature, "
    "and apply a sigmoid to obtain the mixing weights. of the values, where the weight is computed by a "
    "compatibility function.\n\n"
    "[E5] (5 Results > 5.2 Variations, p.6) Table 3 shows results for Zephyr. Removing the gate is 1.2 "
    "points worse than the full model, and quality also drops with too many gates. Bigger models are better, "
    "and dropout is very helpful in avoiding over-fitting.\n\n"
    "[E6] (5 Results > 5.2 Variations, p.6) Bigger models are better, and dropout is very helpful in avoiding "
    "over-fitting on the small corpus.\n\n"
    "[E7] (3 Method, p.3) The Zephyr encoder outperforms recurrent baselines in our own pilot."
)


def plan(field: str) -> list[fp.PlannedFact]:
    return fp.build_plan(field, EVIDENCE, "Zephyr")


# ── Selection ────────────────────────────────────────────────────────────
def test_problem_statements_come_from_the_motivation_sections_never_the_front_matter():
    facts = plan("problem")
    assert {f.eid for f in facts} == {"E2", "E3"}
    assert all(f.claim and f.claim.kind == "statement" and f.requirement == "limitations" for f in facts)
    assert facts[0].priority == "required" and "precludes parallelization" in facts[0].text


def test_approach_takes_only_sentences_about_the_papers_own_work():
    texts = [f.text for f in plan("approach")]
    assert any("In the Zephyr this is reduced to a constant number" in t for t in texts)  # the system's name
    assert not any("grows linearly" in t for t in texts)  # another model's limitation is not the approach


def test_comparisons_read_the_experiment_sections_not_a_method_aside():
    facts = plan("comparisons")
    assert {f.eid for f in facts} <= {"E5", "E6"} and facts
    assert not any("pilot" in f.text for f in facts)  # a method section's aside
    assert not any(f.text.startswith("Table 3 shows") for f in facts)  # a pointer to a table, not a point


def test_a_restated_statement_joins_the_first_ones_provenance():
    (dropout,) = [f for f in plan("comparisons") if "over-fitting" in f.text]
    assert dropout.eid == "E5" and "E6" in dropout.also


def test_architecture_plans_how_a_mechanism_is_computed_but_not_a_chunk_edge_fragment():
    mechanism = [f for f in plan("architecture") if f.requirement == "mechanism"]
    assert [f.eid for f in mechanism] == ["E4"]
    assert mechanism[0].text.startswith("We compute the gate")
    assert fp.statement_fragment("of the values, where the weight is computed by a compatibility function.")
    assert fp.statement_fragment("The output is computed as a weighted sum  Scaled Dot-Product Attention")
    assert not fp.statement_fragment("We compute the gate from the pooled keys [3].")


def test_statements_are_spread_over_items_and_a_statement_field_keeps_five_required():
    topics = [
        ("translation quality", "summarization fluency"),
        ("parsing accuracy", "tagging consistency"),
        ("retrieval precision", "ranking stability"),
        ("speech clarity", "pronunciation coverage"),
        ("image fidelity", "texture sharpness"),
        ("planning depth", "search efficiency"),
        ("memory footprint", "latency variance"),
    ]
    ev = "\n\n".join(
        f"[E{i}] (5 Results, p.{i}) The system outperforms every baseline on {a}. It also improves {b}."
        for i, (a, b) in enumerate(topics, 1)
    )
    facts = fp.build_plan("results", ev)
    required = [f for f in facts if f.priority == "required"]
    assert len(required) == fp.STATEMENT_MAX_REQUIRED
    assert [f.eid for f in required] == ["E1", "E2", "E3", "E4", "E5"]  # one per item before any second


def test_a_statement_with_a_value_ranks_before_one_without():
    ev = (
        "[E1] (5 Results, p.6) Even the small Zephyr surpasses all published models at a fraction of the cost.\n\n"
        "[E2] (5 Results, p.6) Zephyr also outperforms every baseline on parsing despite no task tuning.\n\n"
        "[E3] (5 Results, p.7) Zephyr outperforms the strongest translation baseline by 2.0 BLEU.\n\n"
        "[E4] (5 Results, p.7) On summarization Zephyr achieves a ROUGE-L score of 41.0, outperforming all single "
        "models at less than 1/4 the training cost."
    )
    facts = fp.build_plan("results", ev, "Zephyr")
    assert [f.eid for f in facts][:2] == ["E3", "E4"]  # the two with a score, then the rest
    assert all(f.priority == "required" for f in facts[:2])  # "1/4 the training cost" is a result, not an example


def test_carries_value_needs_a_measured_value():
    assert fp.carries_value("Zephyr reaches 28.4 BLEU [3].")
    assert fp.carries_value("Single-head attention is 0.9 BLEU worse.")
    assert fp.carries_value("It beats the parser trained on only 40K sentences.")
    assert not fp.carries_value("Table 3 shows the results of Section 3.2 [12].")
    assert not fp.carries_value("The two components could be pre-trained jointly.")


# ── Key words and the check ──────────────────────────────────────────────
def test_key_words_are_the_rarest_and_leave_out_the_cue_and_reporting_words():
    rarity = fp.word_rarity(["zephyr attention model", "zephyr attention", "zephyr model resolution"])
    kw = fp.statement_keywords(
        "The Zephyr attention model outperforms baselines, showing reduced effective resolution [4].",
        rarity,
        fp.STATEMENT_CUES["outcomes"],
    )
    assert "outperforms" not in kw and "showing" not in kw and "zephyr" not in kw
    assert {"reduced", "effective", "resolution"} <= set(kw)


def test_a_statement_is_written_only_with_most_of_its_key_words_and_its_own_citation():
    (fact,) = [f for f in plan("approach") if "constant number" in f.text]
    need = fact.claim.need
    assert need == -(-len(fact.claim.keywords) * 2 // 3)
    topic_only = "Zephyr reduces the number of operations to a constant [E3]."
    full = "Zephyr needs a constant number of operations at the cost of reduced effective resolution [E3]."
    assert fp.check_fact(fact, [topic_only]).status == "missing"
    assert fp.check_fact(fact, [full]).status == "written"
    assert fp.check_fact(fact, [full.replace("[E3]", "[E5]")]).status == "misattributed"


def test_the_prompt_explains_statement_facts():
    text = fp.plan_prompt(plan("problem"))
    assert "A statement fact is a point the evidence makes" in text
    assert "for a connection, name the parts" not in text  # that paragraph is for the other claim kinds


# ── Limits ───────────────────────────────────────────────────────────────
def test_a_statement_plan_adds_to_the_checklist_rows_and_a_free_field_gets_limits(monkeypatch):
    monkeypatch.delenv("V2_SUMMARY_CONTRACT", raising=False)
    facts = plan("comparisons")
    required = sum(f.priority == "required" for f in facts)
    rows = "- [E6] Big — BLEU: 28.4; FLOPs: 2.3e19\n- [E6] Base — BLEU: 27.3\n"
    assert sv2.writer_contract("comparisons", facts, rows)["items"] == required + 3
    approach = sv2.writer_contract("approach", plan("approach"))
    assert approach["max_words"] >= sv2.FREE_FIELD_WORDS and approach["max_sentences"] >= sv2.FREE_FIELD_SENTENCES
    assert f"at most {approach['max_words']} words" in sv2.field_system("approach", approach)
    assert sv2.writer_contract("approach") == {}  # no plan, no limits: FIELD_SYSTEM as before


def test_field_prompt_passes_the_main_system_to_the_plan():
    user, system, facts, _ = sv2.field_prompt("approach", "q", "t", "Zephyr", EVIDENCE)
    assert any("constant number" in f.text for f in facts)
    assert "FACT PLAN" in user and "at most" in system
