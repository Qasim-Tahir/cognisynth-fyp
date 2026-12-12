"""
FYP-204: the length cap no longer drops a sentence that states a fact no kept sentence states. Under `plan/1`
a field may grow past its limits by such sentences, planned or not, into the words the summary-wide budget
has left (`summary_word_budget`, `summary_room`, `with_spare`, `_keep_distinct`). The regression cases replay
two frozen Attention drafts (2026-11-18) with no LLM call: Sonnet's architecture answer lost the decoder's
"N = 6 identical layers … third sub-layer" sentence (gt-009), Gemini's comparisons answer the WSJ parsing
F1 91.3 / 92.7 sentence.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import fact_plan as fp
import summarize_v2 as sv2
from tests.fixtures.fakes import StubLLM

FIXTURE = json.loads((Path(__file__).parents[1] / "fixtures" / "fact_trim_fyp204.json").read_text(encoding="utf-8"))


def load_plan(items: list[dict]) -> list[fp.PlannedFact]:
    def claim(d):
        return None if d is None else fp.Claim(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})

    return [
        fp.PlannedFact(
            **{
                **d,
                "subjects": tuple(d["subjects"]),
                "quantities": tuple(fp.Quantity(**q) for q in d["quantities"]),
                "also": tuple(d["also"]),
                "claim": claim(d["claim"]),
                "conditions": tuple(d["conditions"]),
            }
        )
        for d in items
    ]


def case(name: str) -> tuple[dict, list[fp.PlannedFact], dict]:
    c = FIXTURE[name]
    return c, load_plan(c["plan"]), dict(c["limits"])


# ─────────────────────────────────────────────
# the saved drafts
# ─────────────────────────────────────────────
@pytest.mark.parametrize("name", ["sonnet_architecture", "gemini_comparisons"])
def test_without_a_spare_the_cap_cuts_what_the_run_cut(name):
    c, plan, spec = case(name)
    _, cut = sv2.trim_to_length(c["field"], c["draft"], plan, spec)
    assert cut == c["saved_cut"]


def test_the_decoder_sentence_is_kept_within_the_summary_budget():
    c, plan, spec = case("sonnet_architecture")
    grown = sv2.with_spare(spec, c["budget_left"])
    assert grown["spare_words"] == c["budget_left"] - spec["max_words"] == 126
    answer, cut = sv2.trim_to_length(c["field"], c["draft"], plan, grown)
    decoder = c["saved_cut"][0]
    assert decoder.startswith("The decoder also has N = 6 identical layers") and decoder in answer
    # every cut sentence stated something the kept ones did not: all come back, in the draft's order
    assert cut == [] and answer == " ".join(sv2._answer_sentences(c["draft"]))
    assert sv2._words(answer) <= spec["max_words"] + grown["spare_words"]
    # the sentence limit (8) does not bind with a spare: Sonnet's sentences are short
    assert len(sv2._answer_sentences(answer)) > spec["max_sentences"]
    assert sv2.contract_record(c["field"], answer, grown)["failures"] == []


def test_the_wsj_parsing_sentence_is_kept_within_the_summary_budget():
    c, plan, spec = case("gemini_comparisons")
    answer, cut = sv2.trim_to_length(c["field"], c["draft"], plan, sv2.with_spare(spec, c["budget_left"]))
    assert "91.3" in answer and "92.7" in answer and cut == []


def test_the_draft_fit_the_words_and_the_sentence_limit_cut_it():
    c, _, spec = case("sonnet_architecture")
    assert sv2._words(c["draft"]) <= spec["max_words"] < sv2._words(c["draft"]) + c["budget_left"]
    assert len(sv2._answer_sentences(c["draft"])) > spec["max_sentences"]


def test_a_small_spare_brings_back_a_new_value_first():
    sentences = [
        *KEPT,
        "Its self-attention is masked so predictions depend only on earlier positions [E4].",
        "The feed-forward network has inner dimensionality dff = 2048 [E12].",
    ]
    words = sv2._words(KEPT[0])
    keep = sv2._keep_distinct(
        sentences, [0], {"max_words": words, "max_sentences": 1, "spare_words": sv2._words(sentences[2])}
    )
    assert keep == [0, 2]


# ─────────────────────────────────────────────
# what counts as a new fact
# ─────────────────────────────────────────────
KEPT = ["The encoder is a stack of N = 6 identical layers with multi-head self-attention [E4]."]


@pytest.mark.parametrize(
    "sentence, expected",
    [
        ("The feed-forward network has inner dimensionality dff = 2048 [E12].", 2),  # a new value
        ("The encoder stacks six identical layers of multi-head self-attention [E4].", 0),  # a restatement
        ("Its self-attention is masked so predictions depend only on earlier positions [E4].", 1),  # a new claim
        ("The excerpts do not provide the dropout rate of the encoder [E4].", 0),  # an absence remark
        ("The encoder is a stack of identical layers (Table 3) [E4].", 0),  # a pointer is no value
        ("[E4]", 0),
    ],
)
def test_new_fact(sentence, expected):
    assert sv2.new_fact(sentence, KEPT) == expected


def test_two_phrasings_of_one_fact_come_back_once():
    sentences = [*KEPT, "The decoder uses 8 attention heads [E10].", "The decoder has 8 attention heads [E10]."]
    keep = sv2._keep_distinct(sentences, [0], {"max_words": 10, "max_sentences": 1, "spare_words": 100})
    assert keep == [0, 1]


def test_no_spare_restores_nothing():
    sentences = [*KEPT, "The feed-forward network has inner dimensionality dff = 2048 [E12]."]
    assert sv2._keep_distinct(sentences, [0], {"max_words": 10, "max_sentences": 1}) == [0]


# ─────────────────────────────────────────────
# the budget
# ─────────────────────────────────────────────
def test_the_budget_defaults_to_190_words_a_field(monkeypatch):
    monkeypatch.delenv("V2_SUMMARY_WORD_BUDGET", raising=False)
    assert sv2.summary_word_budget() == 190 * len(sv2.SUMMARY_SCHEMA) == 2090
    monkeypatch.setenv("V2_SUMMARY_WORD_BUDGET", "0")
    assert sv2.summary_word_budget() == 0 and sv2.summary_room(0, "results", {}) is None
    for bad in ("-5", "off"):
        monkeypatch.setenv("V2_SUMMARY_WORD_BUDGET", bad)
        with pytest.raises(ValueError, match="V2_SUMMARY_WORD_BUDGET"):
            sv2.summary_word_budget()


def test_room_is_the_budget_less_the_written_words_and_the_pending_shares():
    written = {"abstract": "one two three [E1]", "problem": "four five"}
    # 9 fields still to write besides "approach": 2090 - 5 - 190 * 8
    assert sv2.summary_room(2090, "approach", written) == 2090 - 5 - 190 * 8
    # a --field run keeps the shares of the fields it does not write
    assert sv2.summary_room(2090, "results", {}) == 190


def test_only_plan_1_grows():
    spec = {"version": "plan/1", "max_words": 200, "max_sentences": 8}
    assert sv2.with_spare(spec, 300) == {**spec, "spare_words": 100}
    assert sv2.with_spare(spec, 200) == spec and sv2.with_spare(spec, None) == spec
    shared = {"version": "shared-190/1", "max_words": 190, "max_sentences": 7}
    assert sv2.with_spare(shared, 900) == shared
    assert sv2.with_spare({"max_words": 150, "max_sentences": 6}, 900) == {"max_words": 150, "max_sentences": 6}


def test_answer_field_passes_the_room_to_the_cap():
    c, _, _ = case("sonnet_architecture")
    evidence = "[E1] (3 Model Architecture, p.3) The model has an encoder and a decoder."
    draft = " ".join(
        [
            "The model has an encoder and a decoder [E1].",
            *(f"Filler sentence number {i} restates the encoder and the decoder [E1]." for i in range(9)),
            "The feed-forward network has inner dimensionality dff = 2048 [E1].",
        ]
    )
    plain, _ = sv2.answer_field(
        "architecture", "q", "t", "p", evidence, StubLLM({"text": draft}), verify=False, fact_plan=False
    )
    grown, info = sv2.answer_field(
        "architecture",
        "q",
        "t",
        "p",
        evidence,
        StubLLM({"text": draft}),
        verify=False,
        fact_plan=False,
        budget_left=c["budget_left"],
    )
    assert "2048" not in plain and "2048" in grown
    assert info["contract"]["spare_words"] > 0 and info["contract"]["failures"] == []
