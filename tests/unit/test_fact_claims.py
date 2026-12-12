"""FYP-203: `claims/1` (`V2_FACT_CLAIMS=on`). A value fact carries its key terms and unbound values, the writer
is asked to state each fact whole, and a sentence with the values alone no longer counts as the fact.

Fixture `fact_claims_fyp203.json`: saved field evidence and initial drafts of two runs (Attention, LoRA), the
draft sentences the judge found partial, sentences that restate what it found missing, and golden plan prompts."""

import json
from pathlib import Path

import pytest

import fact_plan as fp
import summarize_v2 as sv
from tests.fixtures.fakes import StubLLM

FIXTURE = json.loads((Path(__file__).parents[1] / "fixtures" / "fact_claims_fyp203.json").read_text(encoding="utf-8"))
CASES = FIXTURE["cases"]
IDS = [f"{c['paper']}-{c['field']}" for c in CASES]


def _evidence(case: dict) -> str:
    return sv.build_evidence(case["chunks"], [], [])[0]


def _plan(case: dict, claims: bool) -> list[fp.PlannedFact]:
    return fp.build_plan(case["field"], _evidence(case), case["system"], claims=claims)


def _fact(plan: list[fp.PlannedFact], fact_id: str) -> fp.PlannedFact:
    return next(f for f in plan if f.id == fact_id)


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_plan_prompts_match_the_golden_renders(case):
    assert fp.plan_prompt(_plan(case, True)) == case["plan_prompt_on"]
    assert fp.plan_prompt(_plan(case, False)) == case["plan_prompt_off"]


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_claims_change_no_fact_choice(case):
    """The same facts, ids, requirements and priorities: only the `claims/1` parts are added, so the plan/1
    limits and the plan/2 fact load (FYP-207) are the same."""
    on, off = _plan(case, True), _plan(case, False)
    strip = {"terms": (), "need": 0, "values": (), "qualifiers": ()}
    assert [fp.PlannedFact(**{**f.__dict__, **strip}) for f in on] == off
    assert any(f.terms or f.values for f in on) and not any(f.terms or f.values for f in off)
    assert sv.fact_load(on) == sv.fact_load(off)
    assert sv.writer_contract(case["field"], on) == sv.writer_contract(case["field"], off)


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_numbers_only_sentence_is_not_the_fact(case):
    on, off = _plan(case, True), _plan(case, False)
    for check in case["checks"]:
        new, old = _fact(on, check["fact_id"]), _fact(off, check["fact_id"])
        assert fp.check_fact(old, [check["numbers_only"]]).status == "written"  # what fact-plan/4 counted
        got = fp.check_fact(new, [check["numbers_only"]])
        assert got.status == "partial", check["judge"]
        missing = [p for i, p in enumerate(new.parts) if i not in got.matched]
        assert missing and all(p.startswith(("key terms", "value ")) for p in missing)


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_whole_sentence_is_the_fact(case):
    on = _plan(case, True)
    for check in case["checks"]:
        assert fp.check_fact(_fact(on, check["fact_id"]), [check["whole"]]).status == "written", check["whole"]


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_whole_sentence_cited_elsewhere_is_misattributed(case):
    on = _plan(case, True)
    for check in case["checks"]:
        fact = _fact(on, check["fact_id"])
        other = next(f"[E{i}]" for i in range(1, 99) if f"E{i}" not in fact.eids)
        got = fp.check_fact(fact, [check["whole"].rsplit("[", 1)[0].rstrip() + f" {other}."])
        assert got.status == "misattributed" and any(i.startswith("provenance:") for i in got.issues)


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_trim_keeps_the_same_sentences_on_the_saved_draft(case):
    """FYP-204's trim on the saved draft: the same kept sentences with and without claims (the drafts state
    no key terms the values-only check would have missed)."""
    on, off = _plan(case, True), _plan(case, False)
    spec = sv.writer_contract(case["field"], off)
    assert sv.trim_to_length(case["field"], case["draft"], on, spec) == sv.trim_to_length(
        case["field"], case["draft"], off, spec
    )


def test_trim_prefers_the_whole_sentence_over_the_numbers_only_one():
    case = CASES[0]
    check = case["checks"][0]
    plan = [_fact(_plan(case, True), check["fact_id"])]
    pair = [check["numbers_only"], check["whole"]]
    assert sv._select_sentences(pair, plan, 0, 1, keep_first=False) == [1]
    plan_off = [_fact(_plan(case, False), check["fact_id"])]
    assert sv._select_sentences(pair, plan_off, 0, 1, keep_first=False) == [0]  # fact-plan/4: a tie, earlier wins


def test_coverage_report_records_the_plan_version():
    case = CASES[0]
    sents = sv._answer_sentences(case["draft"])
    assert fp.coverage_report(_plan(case, True), sents, sents, sents)["plan_schema"] == fp.CLAIMS_PLAN_SCHEMA
    assert fp.coverage_report(_plan(case, False), sents, sents, sents)["plan_schema"] == fp.PLAN_SCHEMA


def test_debug_record_of_a_values_plan_is_unchanged():
    keys = {f for f in fp.PlannedFact.__dataclass_fields__} - {"terms", "need", "values", "qualifiers"}
    off = _plan(CASES[0], False)
    assert all(set(f.as_dict()) == keys for f in off)
    on = _plan(CASES[0], True)
    assert any({"terms", "need", "qualifiers"} <= set(f.as_dict()) for f in on)


def test_flag_and_versions(monkeypatch):
    monkeypatch.delenv("V2_FACT_CLAIMS", raising=False)  # the default since Step 2.1 (2026-12-06): on
    assert fp.claims_version() == fp.CLAIMS_VERSION and fp.plan_schema() == fp.CLAIMS_PLAN_SCHEMA
    monkeypatch.setenv("V2_FACT_CLAIMS", "")  # an empty value is unset
    assert fp.claims_version() == fp.CLAIMS_VERSION
    monkeypatch.setenv("V2_FACT_CLAIMS", "off")
    assert fp.claims_version() == "off" and fp.plan_schema() == fp.PLAN_SCHEMA
    assert not any(f.terms for f in fp.build_plan("training", _evidence(CASES[0]), CASES[0]["system"]))
    monkeypatch.setenv("V2_FACT_CLAIMS", "on")
    assert fp.claims_version() == fp.CLAIMS_VERSION and fp.plan_schema() == fp.CLAIMS_PLAN_SCHEMA
    assert any(f.terms for f in fp.build_plan("training", _evidence(CASES[0]), CASES[0]["system"]))
    monkeypatch.setenv("V2_FACT_CLAIMS", "yes")
    with pytest.raises(ValueError):
        fp.claims_version()


def test_unbound_values_skip_years_counts_and_citations():
    sent = (
        "For English-French, the WMT 2014 dataset of 36M sentences [31, 26] uses two sub-layers and a 32000 vocabulary."
    )
    assert fp.unbound_values(sent, [q for q, _ in fp.quantities(sent)]) == ("32000",)


def test_qualifier_kinds():
    assert fp.qualifier_kinds("FFN(x) = max(0, xW1 + b1)W2 + b2 is applied to each position.") == (
        "formula",
        "mechanism",
    )  # "each" is no condition
    assert fp.qualifier_kinds("Only at test time, the checkpoints are averaged.") == ("condition",)
    assert fp.qualifier_kinds("The encoder is composed of a stack of N = 6 identical layers.") == ("structure",)
    assert fp.qualifier_kinds("BLEU is 28.4.") == ()


def test_claim_terms_leave_out_subjects_units_and_filler():
    sent = "We trained the base models for a total of 100,000 steps or 12 hours."
    terms = fp.claim_terms(sent, {}, ["100,000 steps", "12 hours", "step", "hour"])
    assert "trained" not in terms and "total" not in terms and "steps" not in terms and "base" in terms


@pytest.mark.parametrize("field", ["training", "architecture", "results"])
def test_field_system_states_facts_whole_only_under_claims(monkeypatch, field):
    monkeypatch.setenv("V2_FACT_CLAIMS", "off")
    off = sv.field_system(field)
    assert sv._CLAIMS_RULE not in off
    monkeypatch.setenv("V2_FACT_CLAIMS", "on")
    on = sv.field_system(field)
    assert sv._CLAIMS_RULE in on
    edited = off
    for old, new in sv._CLAIMS_CONTRACT_EDITS:
        assert old not in on
        edited = edited.replace(old, new)
    assert (edited != off) == (field != "results")  # results has no contract edit, only the rule
    assert on.replace(f"\n{sv._CLAIMS_RULE}", "") == edited


@pytest.mark.parametrize("version", ["legacy", "shared-190/1"])
def test_recorded_contracts_keep_their_wording(monkeypatch, version):
    monkeypatch.setenv("V2_SUMMARY_CONTRACT", version)
    monkeypatch.delenv("V2_FACT_CLAIMS", raising=False)
    off = sv.field_system("training")
    monkeypatch.setenv("V2_FACT_CLAIMS", "on")
    assert sv.field_system("training") == off


def test_rewrite_prompt_asks_for_key_terms():
    case = CASES[0]
    plan = _plan(case, True)
    spec = sv.writer_contract(case["field"], plan)
    llm = StubLLM({"text": case["draft"]})
    numbers_only = case["checks"][0]["numbers_only"]
    info: dict = {}
    sv._rewrite_to_fit(
        case["field"],
        plan,
        "USER",
        "SYSTEM",
        llm,
        _evidence(case),
        numbers_only,
        numbers_only,
        lambda text, *a, **k: text,
        info,
        spec=spec,
    )
    prompt = llm.calls[-1]["prompt"]
    assert "It states only part of these required facts" in prompt and "key terms" in prompt
    assert "subject, stage, number, unit, key terms and evidence id" in prompt
    assert "one clause with its values and key terms" in prompt
    llm_off = StubLLM({"text": case["draft"]})
    plan_off = _plan(case, False)
    sv._rewrite_to_fit(
        case["field"],
        plan_off,
        "USER",
        "SYSTEM",
        llm_off,
        _evidence(case),
        numbers_only,
        numbers_only,
        lambda text, *a, **k: text,
        {},
        spec=sv.writer_contract(case["field"], plan_off),
    )
    assert llm_off.calls and "key terms" not in llm_off.calls[-1]["prompt"]


def test_unbound_values_keep_values_that_look_like_years():
    sent = (
        "We use a sequence length of 384 for WikiSQL (Zhong et al., 2017), 768 for MNLI, and 2048 for SAMSum "
        "(Gliwa et al., 2019), with AdamW (Loshchilov & Hutter, 2017) on WMT 2014 data from December 2018."
    )
    assert fp.unbound_values(sent, []) == ("384", "768", "2048")


def _value_fact(**kw) -> fp.PlannedFact:
    sent = "Each training batch contained a set of sentence pairs containing approximately 25000 source tokens."
    q = tuple(q for q, _ in fp.quantities(sent))
    base = dict(
        id="F1",
        requirement="implementation",
        priority="required",
        eid="E5",
        stage="",
        section="",
        subjects=(),
        quantities=q,
        text=sent,
    )
    return fp.PlannedFact(**{**base, **kw})


def test_key_terms_count_only_beside_the_values():
    fact = _value_fact(terms=("batch", "pairs"), need=2)
    numbers_only = "Batches held 25000 source tokens [E5]."
    neighbour = "Each batch is a set of sentence pairs [E5]."
    assert fp.check_fact(fact, [numbers_only, neighbour]).status == "partial"
    assert fp.check_fact(fact, ["Each batch of sentence pairs held 25000 source tokens [E5]."]).status == "written"


def test_short_key_terms_match_whole_words_only():
    fact = _value_fact(terms=("base",), need=1)
    assert fp.check_fact(fact, ["Against the baseline, 25000 source tokens [E5]."]).status == "partial"
    assert fp.check_fact(fact, ["The base model used 25000 source tokens [E5]."]).status == "written"


def test_a_cut_fact_text_gives_no_cut_value():
    tail = "the 36M sentences use a vocabulary of 320"
    sent = "Padding " * ((fp.FACT_TEXT_CHARS - len(tail)) // 8)
    sent = sent + "y" * (fp.FACT_TEXT_CHARS - len(tail) - len(sent) - 1) + " " + tail + "00 word-pieces."
    cut = sent[: fp.FACT_TEXT_CHARS]
    assert cut.endswith(" 320") and "320" in fp.unbound_values(cut, [])  # what the cut text alone gives
    cand = fp._Candidate(fp.FIELD_REQUIREMENTS["training"][0], "E1", "", "", (), cut, False)
    assert fp._claim_extra(cand, (), {})["values"] == ("36M",)


def test_values_only_extras_keep_the_values_rule():
    fact = _value_fact(values=("41.8",), qualifiers=("comparison",))
    prompt = fp.plan_prompt([fact])
    assert fp.VALUES_RULE in prompt and fp.CLAIMS_RULE not in prompt and "value 41.8" in prompt


@pytest.mark.parametrize("version", ["legacy", "shared-190/1"])
def test_recorded_contracts_keep_the_values_plan(monkeypatch, version):
    case = CASES[0]
    monkeypatch.setenv("V2_FACT_CLAIMS", "on")
    monkeypatch.setenv("V2_SUMMARY_CONTRACT", version)
    assert not sv.fact_claims_on()
    _, _, plan, _ = sv.field_prompt(
        case["field"], sv.SUMMARY_SCHEMA[case["field"]], "T", case["system"], _evidence(case)
    )
    assert plan and not any(f.terms or f.values for f in plan)
    monkeypatch.setenv("V2_SUMMARY_CONTRACT", "plan/1")
    assert sv.fact_claims_on()
    _, _, plan, _ = sv.field_prompt(
        case["field"], sv.SUMMARY_SCHEMA[case["field"]], "T", case["system"], _evidence(case)
    )
    assert any(f.terms for f in plan)
