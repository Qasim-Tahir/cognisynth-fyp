"""
FYP-101: deterministic checks on a field answer, with no new LLM call. Comparison words checked against
the numbers they join, citations capped per sentence, and the sentences the length cap dropped kept in
`info`. The first two live examples are the FYP-67 round-2 writer outputs (gpt-oss-120b, 2026-10-12).
"""

from __future__ import annotations

import re

import pytest

import summarize_v2 as sv2
from doc_utils import UNVERIFIED_MARK
from tests.fixtures.fakes import StubLLM

PAPER2VIDEO = (
    "In the PresentQuiz detail accuracy PaperTalker (GPT4.1) attains 0.842, out‑performing PresentAgent GPT4.1 "
    "(0.548) and Veo3 (0.367) while remaining below the human score (0.738) [E5][E6]."
)
DEEPSEEK = (
    "For Chinese overall, Base DeepSeek (0.240) improves on Qwen2.5‑VL‑72B (0.261) and dots.ocr (0.261) and is "
    "comparable to Gemini2.5‑Pro (0.212) [E4][E5]."
)
EDIT_DISTANCE = "[G1] DeepSeek-OCR — edit distance (lower is better) on OmniDocBench [Chinese; overall]: 0.240"


def flags(answer: str, evidence: str = "") -> list[tuple[str, str, str]]:
    return [(c["subject"], c["word"], c["number"]) for c in sv2.comparison_contradictions(answer, evidence)]


def test_a_thin_space_thousands_value_is_one_value():
    assert flags("Model A scores 1\u202f853, which is higher than 900 [E1].") == []  # was "853 is not higher"
    thin = flags("Model A scores 1\u202f853, which is higher than 2\u202f000 [E1].")
    assert [(w, n) for _, w, n in thin] == [("higher than", "2000")]  # as the plain "1853 … 2000" reads
    # an earlier thin-space number must not shift where the compared values are read from
    (c,) = sv2.comparison_contradictions("Over 1\u202f234\u202f567 clips, A reaches 0.5, below D (0.35).", "")
    assert (c["subject"], c["number"]) == ("0.5", "0.35")


# ─────────────────────────────────────────────
# Comparison words against the numbers
# ─────────────────────────────────────────────
def test_live_example_below_a_smaller_value_is_flagged():
    # the subject is the main clause's value, three numbers before "below"
    assert flags(PAPER2VIDEO) == [("0.842", "below", "0.738")]
    (c,) = sv2.comparison_contradictions(PAPER2VIDEO, "")
    assert c["sentence"] == sv2._CITE.sub("", PAPER2VIDEO).strip()
    assert c["correct"] == '"below" contradicts the numbers: 0.842 is not lower than 0.738'


def test_live_example_comparable_different_values_is_flagged():
    # "improves on" 0.261 is right for a lower-is-better edit distance; "comparable to" 0.212 is not
    assert flags(DEEPSEEK, EDIT_DISTANCE) == [("0.240", "comparable to", "0.212")]
    assert flags(DEEPSEEK) == [("0.240", "comparable to", "0.212")]  # no direction needed for "comparable"


@pytest.mark.parametrize(
    "answer",
    [
        # a correct lower-is-better comparison, stated in the sentence or known from the evidence
        "DeepSeek-OCR's edit distance of 0.127 is lower (better) than MinerU's 0.133 [E2].",
        "On edit distance, DeepSeek-OCR (0.127) outperforms MinerU (0.133) [E2].",
        "On content similarity it scores 1.97, higher than PresentAgent (1.47) and far below the human value (5.00).",
        # counts and budgets are not the compared values
        "Gundam reaches 0.127 using 795 tokens, below MinerU's 0.133 [E2].",
        "Small (100 tokens) reaches 0.221, below GOT-OCR2.0 (256 tokens, 0.287).",
        # scientific notation: the mantissas are not values (FYP-67 Attention results, round 2)
        f"The big model costs 2.3{UNVERIFIED_MARK} × 10¹⁹ FLOPs, far lower than GNMT's 1.8{UNVERIFIED_MARK} × 10²⁰ FLOPs.",
        # numbers glued to a model name
        "Qwen2.5-VL-72B trails GPT4.1 on this benchmark.",
        # a new subject resets the comparison
        "A reaches 0.5, beating B (0.4), and C reaches 0.3, below D (0.35).",
        # negated, or different units
        "It is not below the baseline (0.9) at 0.95.",
        "Arena win rate 17.0 % trails HumanMade's 50.0 %.",
        "Precision is 97%, above the 60 points of the baseline.",
        # equal values may be called comparable
        "Base reaches 0.212, comparable to Gemini2.5-Pro (0.212).",
    ],
)
def test_correct_or_uncheckable_comparisons_are_not_flagged(answer):
    assert flags(answer, EDIT_DISTANCE) == []


def test_a_fraction_is_not_a_compared_value():
    # Attention (v3 writer dry run, 2026-11-23): "less than 1/4 the training cost" was read as 41.0 against 1 and 4,
    # flagged, and rewritten to "at compared with 1/4 the training cost". A fraction or a slash pair is a ratio.
    true = (
        "The big model achieves a BLEU score of 41.0, outperforming all of the previously published single models, "
        "at less than 1/4 the training cost of the previous state-of-the-art model [E1]."
    )
    assert flags(true) == []
    assert sv2.remove_contradicted(true, "") == (true, [])
    assert flags("Scores of 30.1/45.2 are higher than 29.0/44.0 [E1].") == []  # pairs: which value is which?
    assert flags("A reaches 0.5, above B (0.6), at 1/4 the cost.") == [("0.5", "above", "0.6")]  # others still read


def test_better_and_worse_need_a_known_direction():
    wrong = "On edit distance, Small (0.221) outperforms GOT-OCR2.0 (0.187)."
    assert flags(wrong, EDIT_DISTANCE) == [("0.221", "outperforms", "0.187")]
    assert "(lower is better)" in sv2.comparison_contradictions(wrong, EDIT_DISTANCE)[0]["correct"]
    assert flags(wrong.replace("On edit distance, ", ""), "") == []  # direction unknown: not judged
    assert flags("Accuracy ↑: PaperTalker (0.646) trails Veo3 (0.133).", "") == []
    assert flags("PaperTalker accuracy (0.646) trails Veo3 (0.133).", "[E1] table\nModel — Accuracy ↑: 0.646") == [
        ("0.646", "trails", "0.133")
    ]


def test_each_clause_has_its_own_subject():
    answer = "Small reaches 0.221, above Qwen (0.214); Base reaches 0.137, above dots.ocr (0.182)."
    assert flags(answer) == [("0.137", "above", "0.182")]


def test_metric_directions_from_graph_facts_and_arrows():
    ev = EDIT_DISTANCE + "\n\n[E2] table (p.9) Table 2\nModel — PresentQuiz Acc. ↑: 0.842; Cost ↓: 0.001"
    assert sv2.metric_directions(ev) == {"edit distance": "lower", "presentquiz acc": "higher", "cost": "lower"}


# ─────────────────────────────────────────────
# Citation cap
# ─────────────────────────────────────────────
SPAM = (
    "Against GPT-4o, which records an overall English edit distance of 0.233, DeepSeek-OCR is markedly lower "
    "(better) " + "".join(f"[G{i}]" for i in range(3, 21)) + "[E2][E3][E4][E5]. It also wins on tables [E1]."
)
SPAM_EVIDENCE = "\n\n".join(
    [f"[G{i}] DeepSeek-OCR — edit distance on Fox: 0.0{i}" for i in range(3, 21)]
    + [
        "[E1] tables",
        "[E2] text\nGPT-4o 0.233 overall",
        "[E3] text\nno numbers",
        "[E4] table\nGPT-4o — overall: 0.233",
        "[E5] x",
    ]
)


def test_live_example_22_citations_keep_the_ids_holding_the_numbers():
    answer, capped = sv2.cap_citations(SPAM, SPAM_EVIDENCE)
    assert answer.endswith(
        "markedly lower (better) [E2][E4][G3][G4]. It also wins on tables [E1].".replace(
            "[E2][E4][G3][G4]", "[G3][G4][E2][E4]"
        )
    )
    (c,) = capped
    assert c["kept"] == ["G3", "G4", "E2", "E4"] and len(c["dropped"]) == 18
    assert sv2.MAX_CITATIONS_PER_SENTENCE == 4


def test_citations_under_the_cap_and_grouped_ids_are_left_alone():
    answer = "FooNet reaches 97.3% [E1, E2][G1]."
    assert sv2.cap_citations(answer, "[E1] 97.3") == (answer, [])
    many = "FooNet reaches 97.3% [E1, 2, 3][G1][G2] and 88.1 [E3]."
    out, capped = sv2.cap_citations(many, "[E1] a\n\n[E2] 88.1\n\n[E3] 97.3 88.1\n\n[G1] b\n\n[G2] c")
    assert out == "FooNet reaches 97.3% [E1][E2][E3][G1] and 88.1." and capped[0]["dropped"] == ["G2"]


# ─────────────────────────────────────────────
# Trimmed text
# ─────────────────────────────────────────────
def test_trim_to_length_returns_the_dropped_sentences():
    sentences = [f"Sentence {i} has a few words in it [E1]." for i in range(1, 10)]
    kept, dropped = sv2.trim_to_length("training", " ".join(sentences))
    assert kept == " ".join(sentences[:7]) and dropped == sentences[7:]
    assert sv2.fit_length("training", " ".join(sentences)) == (kept, 2)
    assert sv2.trim_to_length("abstract", " ".join(sentences)) == (" ".join(sentences), [])


def test_answer_field_keeps_what_the_cap_cut():
    sentences = [f"Sentence {i} has a few words in it." for i in range(1, 10)]
    llm = StubLLM({"text": " ".join(sentences)})
    _, info = sv2.answer_field("training", "q", "t", "p", "[E1] evidence", llm, verify=False)
    assert info["trimmed_text"] == " ".join(sentences[7:]) and info["trimmed_sentences"] == 2
    _, info = sv2.answer_field("training", "q", "t", "p", "[E1] evidence", StubLLM({"text": "Short."}), verify=False)
    assert "trimmed_text" not in info


# ─────────────────────────────────────────────
# answer_field: the repair call is shared, leftovers are marked
# ─────────────────────────────────────────────
EVIDENCE = (
    "[E5] table (p.9) Table 2\nPaperTalker — PresentQuiz detail: 0.842\nHuman — PresentQuiz detail: 0.738\n"
    "PresentAgent — PresentQuiz detail: 0.548\nVeo3 — PresentQuiz detail: 0.367"
)


def test_a_contradiction_uses_the_number_repair_call():
    fixed = "PaperTalker attains 0.842, above the human score (0.738) [E5]."
    llm = StubLLM({"text": [PAPER2VIDEO.replace("[E5][E6]", "[E5]"), fixed]})
    answer, info = sv2.answer_field("comparisons", "q", "t", "PaperTalker", EVIDENCE, llm, verify=True)
    assert len(llm.calls) == 2 and answer == fixed and info["repaired"]
    assert "0.842 is not lower than 0.738" in llm.calls[1]["prompt"]
    assert "do not appear in the evidence" not in llm.calls[1]["prompt"]
    assert info["comparison_check"]["after_repair"] == [] and info["unsupported_kept"] == []


def test_numbers_and_comparisons_share_one_repair():
    first = "PaperTalker attains 0.842 and 0.999, while remaining below the human score (0.738) [E5]."
    llm = StubLLM({"text": [first, first]})
    answer, info = sv2.answer_field("comparisons", "q", "t", "PaperTalker", EVIDENCE, llm, verify=True)
    assert len(llm.calls) == 2  # no third call for the comparison
    prompt = llm.calls[1]["prompt"]
    assert "do not appear in the evidence: 0.999" in prompt and "contradict the numbers" in prompt
    # FYP-129: the comparison the repair left wrong is taken out, the values kept; only the number is marked
    assert (
        answer == f"PaperTalker attains 0.842 and 0.999{UNVERIFIED_MARK}, compared with the human score (0.738) [E5]."
    )
    kinds = {(e["number"], e["kind"]) for e in info["unsupported_kept"]}
    assert kinds == {("0.999", "not_in_evidence")}
    (r,) = info["comparison_check"]["removed"]
    assert r["removed"] == ", while remaining below" and r["replaced_by"] == ", compared with"
    assert info["comparison_check"]["after_repair"][0]["number"] == "0.738"


def test_without_verify_the_comparison_is_not_checked_but_citations_are_capped():
    llm = StubLLM({"text": SPAM})
    _, info = sv2.answer_field("results", "q", "t", "p", SPAM_EVIDENCE, llm, verify=False)
    assert len(llm.calls) == 1 and "comparison_check" not in info
    assert info["citations_capped"][0]["kept"] == ["G3", "G4", "E2", "E4"]
    assert info["citations"] == ["E1", "E2", "E4", "G3", "G4"]


def test_diagnose_unsupported_names_a_contradicted_comparison():
    kept = [{"sentence": "s", "number": "0.738", "kind": "comparison"}]
    (e,) = sv2.diagnose_unsupported(kept, {"0.738": ["c1"]}, [{"id": "c1", "status": "chosen"}])
    assert e["where_found"] == "comparison_contradicted" and e["chunk_ids"] == ["c1"]


def test_a_connective_starts_a_new_subject_only_when_a_value_follows_it():
    # FYP-67 round 2, DeepSeek comparisons: "beat" belongs to Base / Large, not to Small's 0.221
    answer = (
        "On English overall edit distance, the Small DeepSeek variant (0.221) is higher (worse) than Qwen2.5-VL-72B "
        "(0.214) while the Base (0.137) and Large (0.138) variants are lower (better) than Qwen2.5-VL-72B and also "
        "beat dots.ocr (0.182) and Gemini2.5-Pro (0.148)."
    )
    assert flags(answer, EDIT_DISTANCE) == []
    # normalised as mark_unverified matches it; FYP-132: "the Base (0.137) and Large (0.138) variants are …
    # beat" has both values as subjects, so both fail against 0.120
    assert flags(answer.replace("(0.148)", "(0.120)"), EDIT_DISTANCE) == [
        ("0.137", "beat", "0.12"),
        ("0.138", "beat", "0.12"),
    ]
    # the nearest value before the comparison word is its subject
    assert flags("Tiny scores 0.386 and Small 0.221, with Small beating GOT-OCR2.0 (0.287).", EDIT_DISTANCE) == []


# ─────────────────────────────────────────────
# Number check: rounded forms and differences (ensemble run of 2026-11-11)
# ─────────────────────────────────────────────
CHART = (
    "[E8] figure (4.2.3 Ensemble learning, p.10) [RESULT_CHART] A line chart indicating a best threshold of "
    "0.5133333333333333 achieving an IoU of 0.883125."
)
TABLE4 = "[E3] table (p.14) Table 4\nEnsemble — IoU: 0.888; Accuracy: 97.3\nLinkNet — IoU: 0.885; Accuracy: 94.4"


@pytest.mark.parametrize(
    ("answer", "bad"),
    [
        ("The best threshold is 0.5133, with an IoU of 0.883 [E8].", []),  # rounded and truncated forms
        ("The best threshold is 0.51 [E8].", []),
        ("The best threshold is 0.52 [E8].", ["0.52"]),  # not a rounding of 0.5133…
        ("The best threshold is 0.5 [E8].", ["0.5"]),  # one significant digit says too little to be a copy
        ("The IoU is 0.8832 [E8].", ["0.8832"]),  # more digits than a rounding gives
        ("The IoU is 88 [E8].", ["88"]),  # another scale: not a rounded form
    ],
)
def test_a_rounded_form_of_an_evidence_number_is_supported(answer, bad):
    assert sv2.unsupported_numbers(answer, CHART) == bad


@pytest.mark.parametrize(
    ("answer", "bad"),
    [
        ("The ensemble reaches 0.888 against 0.885, a gain of +0.003 [E3].", []),
        ("Accuracy rises from 94.4 to 97.3, that is 2.9 points [E3].", []),
        ("The ensemble reaches 0.888, a gain of 0.003 [E3].", ["0.003"]),  # 0.885 is not stated next to it
        ("The ensemble reaches 0.888 against 0.885, a gain of 0.004 [E3].", ["0.004"]),  # wrong arithmetic
        ("It reaches 0.888 and 97.3, which are 96.412 apart [E3].", ["96.412"]),  # an IoU minus an accuracy
        ("It reaches 0.888 against 0.777, a gain of 0.111 [E3].", ["0.777", "0.111"]),  # an operand is unsupported
        # the operands may be one sentence back, no further: unrelated values often differ by a third
        ("The ensemble reaches 0.888 [E3]. LinkNet reaches 0.885, so the gain is 0.003 [E3].", []),
        ("The cost is 2.9 × 10¹⁹ FLOPs. It is robust. Accuracy is 97.3 against 94.4 [E3].", ["2.9"]),
    ],
)
def test_a_difference_of_two_supported_numbers_in_the_answer_is_supported(answer, bad):
    assert sv2.unsupported_numbers(answer, TABLE4) == bad


# ─────────────────────────────────────────────
# A repair corrects the answer it was given; it is not a second draft
# ─────────────────────────────────────────────
RESULTS_EVIDENCE = TABLE4 + "\n\n" + CHART + "\n\n[E5] (p.15) On F3 the ensemble reaches an IoU of 0.931."
DRAFT = "The ensemble reaches an IoU of 0.888 [E3]. Its accuracy of 97.3 % is matching LinkNet's 94.4 % [E3]."
ADDED = "The ensemble also achieved an IoU of 0.931 % at the optimal threshold of 0.5133 [E8]."


def test_a_sentence_the_repair_adds_from_other_evidence_is_dropped():
    fixed = "The ensemble reaches an IoU of 0.888 [E3]. Its accuracy of 97.3 % is above LinkNet's 94.4 % [E3]."
    llm = StubLLM({"text": [DRAFT, f"{fixed} {ADDED}"]})
    answer, info = sv2.answer_field("results", "q", "t", "Ensemble", RESULTS_EVIDENCE, llm, verify=True)
    assert answer == fixed and info["repaired"] and info["unsupported_kept"] == []
    assert info["repair_added"] == [{"call": "number_repair", "sentences": [ADDED]}]
    assert "do not add" in llm.calls[1]["prompt"].lower()
    # a sentence that keeps a number or a citation of the answer it repairs is a correction, not an addition
    assert sv2.drop_added_sentences(DRAFT, fixed) == (fixed, [])
    assert sv2.drop_added_sentences(DRAFT, "It also scores 0.931 on F3 [E3].") == (
        "It also scores 0.931 on F3 [E3].",
        [],
    )
    assert sv2.drop_added_sentences(DRAFT, "The method is robust.") == ("The method is robust.", [])


def test_a_repair_with_more_unsupported_numbers_is_not_kept():
    worse = "The ensemble reaches an IoU of 0.888 and 0.777 [E3]. Its accuracy is 55.5 % [E3]."
    llm = StubLLM({"text": [DRAFT.replace("0.888", "0.999"), worse]})
    answer, info = sv2.answer_field("results", "q", "t", "Ensemble", RESULTS_EVIDENCE, llm, verify=True)
    assert "0.999" in answer and "0.777" not in answer and not info["repaired"]
    assert info["repair_rejected"] == [{"call": "number_repair", "unsupported": [["0.999"], ["0.777", "55.5"]]}]
    assert info["drafts"][-1] == {"call": "number_repair", "text": worse, "trimmed_sentences": 0, "accepted": False}
    assert info["unsupported"] == ["0.999"]  # what stays is marked as before


def test_a_repair_that_replaces_the_flagged_number_is_kept():
    fixed = DRAFT.replace("is matching", "is above")
    llm = StubLLM({"text": [fixed.replace("0.888", "0.999"), fixed]})
    answer, info = sv2.answer_field("results", "q", "t", "Ensemble", RESULTS_EVIDENCE, llm, verify=True)
    assert answer == fixed and info["repaired"] and "repair_rejected" not in info and "repair_added" not in info


# ─────────────────────────────────────────────
# Citation markers in the forms the writer drifts to
# ─────────────────────────────────────────────
def test_stray_citation_forms_are_normalised_and_stripped():
    known = {"E1", "E2", "E3"}
    raw = "A reaches 0.888 (E3). B adds a gain (E1 vs E3). C holds [ E2 ]. D is 【E1†L3】. Nothing on cost [none]. End [ ]."
    text = sv2._normalise_citations(raw, known)
    assert text == "A reaches 0.888 [E3]. B adds a gain [E1, E3]. C holds [E2]. D is [E1]. Nothing on cost. End."
    assert sv2._CITE.sub("", text) == "A reaches 0.888. B adds a gain. C holds. D is. Nothing on cost. End."
    assert sv2.residual_markers(sv2._CITE.sub("", text)) == []
    # brackets that are not this answer's evidence ids are left alone
    assert (
        sv2._normalise_citations("Layer (E9) and block (G1) use [CLS].", known)
        == "Layer (E9) and block (G1) use [CLS]."
    )
    assert sv2._normalise_citations("It scores 0.5 (E3).") == "It scores 0.5 (E3)."  # no ids given: no guessing


def test_citation_ranges_become_one_canonical_group():
    known = {f"E{i}" for i in range(1, 41)} | {"G1"}
    cases = {
        "Set by size [E1\u2013G1].": "Set by size [E1, G1].",
        "Set by size [E1-G1].": "Set by size [E1, G1].",
        "Seen in [E1-E4].": "Seen in [E1, E2, E3, E4].",
        "Seen in [E1\u2013E4].": "Seen in [E1, E2, E3, E4].",
        "Seen in [E1 to E4].": "Seen in [E1, E2, E3, E4].",
        "Seen in [E1-4].": "Seen in [E1, E2, E3, E4].",
        "Seen in [E1, E3-E5].": "Seen in [E1, E3, E4, E5].",
        "Seen by the excerpts [E1]-[E4].": "Seen by the excerpts [E1, E2, E3, E4].",
        "Seen by the excerpts [E1]\u2013[E4].": "Seen by the excerpts [E1, E2, E3, E4].",
        "Seen by the excerpts [E1] to [E4].": "Seen by the excerpts [E1, E2, E3, E4].",
        "Seen [E1]-[E16].": "Seen [" + ", ".join(f"E{i}" for i in range(1, 17)) + "].",
        "Seen [E1-E40].": "Seen [E1, E40].",  # spans more than 30 ids: the endpoints only
        "Seen [E4-E1].": "Seen [E4, E1].",  # not ascending
    }
    for raw, want in cases.items():
        text = sv2._normalise_citations(raw, known)
        assert text == want, raw
        plain = sv2._CITE.sub("", text)
        assert not re.search(r"[-\u2013\u2014]|\bto\b", plain), (raw, plain)
        assert sv2.residual_markers(plain) == [], raw
    assert sv2._CITE.sub("", sv2._normalise_citations("by the excerpts [E1]-[E16].", known)) == "by the excerpts."


def test_parenthesised_range_is_a_citation_only_when_every_id_is_known():
    assert sv2._normalise_citations("Held (E1-E3).", {"E1", "E2", "E3"}) == "Held [E1, E2, E3]."
    assert sv2._normalise_citations("Held (E1-E3).", {"E1", "E3"}) == "Held (E1-E3)."
    assert sv2._normalise_citations("Held (E1-E3).") == "Held (E1-E3)."
    # a hyphenated word beside a citation is not a range
    assert sv2._normalise_citations("It is state-of-the-art [E2].", {"E2"}) == "It is state-of-the-art [E2]."
    assert sv2._normalise_citations("A pre-E2 stage [E2].", {"E2"}) == "A pre-E2 stage [E2]."


def test_numbers_inside_names_are_not_row_mismatches():
    sentence = "Method: DeepLabV3+ResNet-50 with Accuracy: 94.4%."
    mism = [{"sentence": sentence, "number": "50", "correct": "50 is part of the model name"}]
    kept, dropped = sv2.split_name_numbers(mism)
    assert kept == [] and dropped == mism
    for name in ("ResNet-50", "EfficientNetB7", "gpt-4", "ViT-B/16"):
        num = re.findall(r"\d+", name)[-1]
        m = {"sentence": f"{name} reaches 0.9.", "number": num, "correct": ""}
        assert sv2.split_name_numbers([m]) == ([], [m]), name
    # a standalone number, or one that also appears on its own, is still a mismatch
    for sent, num in (
        ("It trains for 50 epochs.", "50"),
        ("IoU 0.857 on val.", "0.857"),
        ("Accuracy is 94.4%.", "94.4"),
        ("ResNet-50 trains for 50 epochs.", "50"),
    ):
        m = {"sentence": sent, "number": num, "correct": ""}
        assert sv2.split_name_numbers([m]) == ([m], []), sent


def test_row_check_drops_name_numbers_and_reports_them(monkeypatch):
    sentence = "Method: DeepLabV3+ResNet-50 with Accuracy: 94.4%."
    name = {"sentence": sentence, "number": "50", "correct": "part of the name"}
    real = {"sentence": "It trains for 50 epochs.", "number": "50", "correct": "row B"}
    monkeypatch.setattr(sv2, "number_provenance", lambda a, e: [])
    monkeypatch.setattr(sv2, "paren_pair_mismatches", lambda a, e: [name, real])
    dropped: list = []
    out, _ = sv2.row_check("x", "y", None, None, dropped)
    assert out == [real] and dropped == [name]
    assert sv2.row_check("x", "y", None)[0] == [real]


def test_answer_field_cleans_the_markers_and_reports_what_is_left():
    evidence = "[E5] table (p.9) Table 2\nPaperTalker — PresentQuiz detail: 0.842"
    llm = StubLLM({"text": "PaperTalker attains 0.842 (E5). The excerpts do not cover cost [none]."})
    answer, info = sv2.answer_field("abstract", "q", "t", "PaperTalker", evidence, llm, verify=True)
    # plan/1: the sentence that only says what the excerpts lack leaves the answer, its "[none]" already gone
    assert answer == "PaperTalker attains 0.842 [E5]."
    assert info["absence_removed"] == ["The excerpts do not cover cost."]
    assert info["citations"] == ["E5"] and "residual_markers" not in info
    llm = StubLLM({"text": "PaperTalker attains 0.842 (E7). It is fast {E5}."})
    answer, info = sv2.answer_field("abstract", "q", "t", "PaperTalker", evidence, llm, verify=True)
    assert info["residual_markers"] == ["(E7)", "{E5}"]


def test_a_new_sentence_may_replace_a_flagged_one_but_not_add_to_it():
    before = "It used 77M invented pages [E1]. It ran for 400 steps [E2]."
    after = "It used 30M pages [E4]. It ran for 400 steps [E2]. Its loss is 0.138 [E5]."
    # "30M pages" takes the place of the flagged "77M" sentence; the loss sentence is one more than was asked
    assert sv2.drop_added_sentences(before, after, ["77"]) == (
        "It used 30M pages [E4]. It ran for 400 steps [E2].",
        ["Its loss is 0.138 [E5]."],
    )
    assert sv2.drop_added_sentences(before, after)[1] == ["It used 30M pages [E4].", "Its loss is 0.138 [E5]."]
