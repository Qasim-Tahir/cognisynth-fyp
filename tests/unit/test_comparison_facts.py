"""
FYP-129: comparison words bound to the result rows of one experiment. The rows are read back from the
evidence's [G#] comparison lines (comparison_facts), grouped by results_core.align_rows. A comparison is
verified, contradicted or unresolved; what is still contradicted after the repair and the length cap is
taken out of the answer, its facts kept. The four sentences are the DeepSeek-OCR run
2026-10-14_233758_deepseek_18626 (gpt-oss-120b), with its [G#] lines.
"""

from __future__ import annotations

import pytest

import comparison_facts as cf
import summarize_v2 as sv2
from tests.fixtures.fakes import StubLLM, neo4j_mock
from tests.fixtures.mode_tables import build_graph
from tests.unit.test_summarize_v2_comparisons import records

CHINESE = (
    "edit distance on OmniDocBench [Chinese / overall] (lower is better) (p.11): **DeepSeek-OCR [Tokens=1853; "
    "Mode=Gundam-M †200dpi]: 0.157** | dots.ocr †200dpi [Tokens=5545]: 0.16 | **DeepSeek-OCR [Tokens=795; "
    "Mode=Gundam]: 0.181** | **DeepSeek-OCR [Tokens=400; Valid Tokens=285; Mode=Large]: 0.208** | Gemini2.5-Pro: "
    "0.212 | PPstructure-v3: 0.223 | MinerU2.0 [Tokens=6790]: 0.238 | **DeepSeek-OCR [Tokens=256; Valid "
    "Tokens=182; Mode=Base]: 0.24** | MinerU-2.1.1: 0.244 | dots.ocr [Tokens=3949]: 0.261 | **DeepSeek-OCR "
    "[Tokens=100; Mode=Small]: 0.284** | **DeepSeek-OCR [Tokens=64; Mode=Tiny]: 0.361**"
)
ENGLISH = (
    "edit distance on OmniDocBench [English / overall] (lower is better) (p.11): **DeepSeek-OCR [Tokens=1853; "
    "Mode=Gundam-M †200dpi]: 0.123** | dots.ocr †200dpi [Tokens=5545]: 0.125 | **DeepSeek-OCR [Tokens=795; "
    "Mode=Gundam]: 0.127** | MinerU2.0 [Tokens=6790]: 0.133 | **DeepSeek-OCR [Tokens=256; Valid Tokens=182; "
    "Mode=Base]: 0.137** | **DeepSeek-OCR [Tokens=400; Valid Tokens=285; Mode=Large]: 0.138** | Gemini2.5-Pro: "
    "0.148 | PPstructure-v3: 0.152 | MonkeyOCR-1.2B: 0.154 | MinerU-2.1.1: 0.162 | **DeepSeek-OCR [Tokens=100; "
    "Mode=Small]: 0.221** | **DeepSeek-OCR [Tokens=64; Mode=Tiny]: 0.386**"
)
EVIDENCE = f"[E1] text\nnothing numeric\n\n[G1] {CHINESE}\n\n[G2] {ENGLISH}"

# the four sentences (thin spaces as gpt-oss wrote them)
S1 = (
    "The Small model also yields a Chinese overall edit\u2011distance of\u202f0.284, outperforming larger VLMs such as "
    "Qwen2.5\u2011VL\u20117B (0.399) and Gemini2.5\u2011Pro (0.212) on the same benchmark\u202f[E1][G1]."
)
S2_S3 = (
    "On the English\u2011overall edit\u2011distance metric the Base variant (256 tokens, 182 valid) attains\u202f0.137, "
    "which is lower (better) than MinerU2.0\u2019s\u202f0.133 and dots.ocr\u2019s\u202f0.125\u202f[G2]; the Large variant "
    "(400 tokens, 285 valid) scores\u202f0.138, also lower than the baselines."
)
S4 = (
    "For Chinese\u2011overall, the Gundam\u2011M mode (1\u202f853 tokens) records\u202f0.157, beating MinerU2.0\u2019s\u202f0.238 "
    "and dots.ocr\u2019s\u202f0.160\u202f[G1]; the Base mode (256 tokens) achieves\u202f0.240, still better than those "
    "baselines."
)
CONCLUSION = (
    "DeepSeek\u2011OCR shows that compressing long textual contexts into a small set of vision tokens is feasible, "
    "achieving 97\u202f% OCR precision when the compression ratio is below\u202f10\u00d7 and retaining about 60\u202f% "
    "accuracy even at a 20\u00d7 ratio, which highlights strong near\u2011lossless performance for moderate compression."
)


def verdicts(answer: str, evidence: str = EVIDENCE) -> list[tuple[str, str, str]]:
    return [(c["subject"].strip(), c["word"], c["verdict"]) for c in sv2.comparison_report(answer, evidence)]


# ─────────────────────────────────────────────
# Rows from the [G#] lines
# ─────────────────────────────────────────────
def test_the_rows_read_back_are_the_rows_comparison_tables_printed():
    _, rels, _ = build_graph()
    recs = records(rels)
    driver, _ = neo4j_mock(lambda q, p: recs)
    lines = sv2.comparison_tables(driver, "DeepSeek-OCR", max_models=40)
    evidence, _ = sv2.build_evidence([], [], lines)
    groups = cf.comparison_groups(evidence)
    assert len(groups) == len(lines)
    printed = {(r["model"], r["setting"], r["value"]) for g in groups for r in g.rows}
    stored = {(r["model"], r["setting"], r["value"]) for r in recs}
    assert printed and printed <= stored  # every row read back is an edge as stored, setting included
    assert all(r["primary"] == (r["model"] == "DeepSeek-OCR") for g in groups for r in g.rows)


def test_the_comparison_lines_select_graph_facts_keeps_read_back_unchanged():
    # FYP-132: selection reorders and trims [G#] facts, but a comparison line it keeps is printed as is
    # and comes first, so the groups read back are those of the lines it kept.
    _, rels, _ = build_graph()
    recs = records(rels)
    driver, _ = neo4j_mock(lambda q, p: recs)
    lines = sv2.comparison_tables(driver, "DeepSeek-OCR", max_groups=3)
    stray = sv2.GraphFact(
        "DeepSeek-OCR — edit distance on OmniDocBench: 0.1", ["chunk_00001"], kind="score", stated=["0.1"]
    )
    kept = sv2.select_graph_facts("results", [stray, *lines], [])
    assert kept[: len(lines)] == lines
    evidence, _ = sv2.build_evidence([], [], kept)
    alone, _ = sv2.build_evidence([], [], lines)
    assert [(g.metric, g.condition, g.rows) for g in cf.comparison_groups(evidence)] == [
        (g.metric, g.condition, g.rows) for g in cf.comparison_groups(alone)
    ]


def test_groups_carry_direction_identity_and_primary_rows():
    (g1, g2) = cf.comparison_groups(EVIDENCE)
    assert (g1.metric, g1.dataset, g1.condition, g1.direction) == (
        "edit distance",
        "OmniDocBench",
        "Chinese / overall",
        "lower",
    )
    assert g2.eids == ["G2"] and len(g2.rows) == 12 and sum(r["primary"] for r in g2.rows) == 6
    base = next(r for r in g1.rows if r["identity"] == "Tokens=256; Valid Tokens=182; Mode=Base")
    assert (base["number"], cf.mode_name(base), cf.row_names(base)) == (0.24, "Base", ["DeepSeek-OCR", "Base"])
    assert [r["model"] for r in g1.others][:2] == ["dots.ocr †200dpi", "Gemini2.5-Pro"]


def test_unknown_direction_and_conflicting_rows():
    unknown = "[G1] acc on X (direction unknown; rows not ranked) (p.2): **A: 0.5** | B: 0.4"
    mixed = "[G1] acc on X (rows disagree on direction; not ranked) (p.2): **A: 0.5** | B: 0.4"
    assert cf.comparison_groups(unknown)[0].direction is None and cf.comparison_groups(mixed)[0].direction is None
    twice = (
        "[G1] acc on X (higher is better): **A: 0.5** | B: 0.4\n\n[G2] acc on X (higher is better): **A: 0.5** | B: 0.3"
    )
    (g,) = cf.comparison_groups(twice)
    assert g.eids == ["G1", "G2"] and g.conflicts == ["B: 0.3 | 0.4"]


def test_the_writer_gets_each_main_row_against_the_other_rows():
    block = cf.comparison_prompt(cf.comparison_groups(EVIDENCE))
    assert block.startswith("COMPARISON FACTS")
    assert "[G2] edit distance on OmniDocBench [English / overall], lower is better:" in block
    assert (
        "- DeepSeek-OCR Base (0.137): worse than dots.ocr †200dpi (0.125), MinerU2.0 (0.133); better than the other 4"
        in block
    )
    assert "- DeepSeek-OCR Gundam-M (0.157): better than all 6 other rows of this line" in block
    assert (
        "- DeepSeek-OCR Base (0.24): better than MinerU-2.1.1 (0.244), dots.ocr (0.261); worse than the other 4"
        in block
    )
    assert (
        cf.comparison_prompt(
            cf.comparison_groups("[G1] acc on X (direction unknown; rows not ranked): **A: 1** | B: 2")
        )
        == ""
    )
    assert (
        len(cf.comparison_prompt(cf.comparison_groups(EVIDENCE), max_chars=10).split("\n[G")) == 2
    )  # one group at least


# ─────────────────────────────────────────────
# The four reported sentences
# ─────────────────────────────────────────────
def test_sentence_1_outperforming_a_lower_edit_distance_is_caught():
    # the metric is named "edit\u2011distance" (U+2011) and the direction comes from the bound experiment
    assert verdicts(S1) == [("0.284", "outperforming", "unresolved"), ("0.284", "outperforming", "contradicted")]
    (c,) = sv2.comparison_contradictions(S1, EVIDENCE)
    assert c["correct"] == '"outperforming" contradicts the numbers: 0.284 is not lower than 0.212 (lower is better)'
    assert sv2.comparison_report(S1, EVIDENCE)[0]["reason"] == "values from different experiments"  # 0.399: no such row


def test_sentences_2_and_3_lower_than_named_and_plural_baselines():
    assert verdicts(S2_S3) == [
        ("0.137", "lower (better) than", "contradicted"),
        ("0.137", "lower (better) than", "contradicted"),
        ("0.138", "lower than", "contradicted"),
    ]
    plural = sv2.comparison_contradictions(S2_S3, EVIDENCE)[2]
    assert plural["targets"] == "the baselines: dots.ocr †200dpi (0.125), MinerU2.0 (0.133)"  # the two named before


def test_sentence_4_better_than_those_baselines():
    assert verdicts(S4) == [
        ("0.157", "beating", "verified"),
        ("0.157", "beating", "verified"),
        ("0.240", "better than", "contradicted"),
    ]
    c = sv2.comparison_contradictions(S4, EVIDENCE)[0]
    assert c["correct"].endswith("0.240 is not lower than dots.ocr †200dpi (0.16), MinerU2.0 (0.238) (lower is better)")


def test_removal_keeps_the_values_and_citations_and_drops_only_the_comparison():
    answer = " ".join([S1, S2_S3, S4])
    out, removed = sv2.remove_contradicted(answer, EVIDENCE)
    assert sv2.comparison_contradictions(out, EVIDENCE) == []
    assert (
        "0.284, compared with larger VLMs such as Qwen2.5\u2011VL\u20117B (0.399) and Gemini2.5\u2011Pro (0.212)" in out
    )
    assert (
        "attains\u202f0.137, compared with MinerU2.0\u2019s\u202f0.133 and dots.ocr\u2019s\u202f0.125\u202f[G2];" in out
    )
    assert out.endswith(
        "scores\u202f0.138. " + S4.split("; the Base")[0] + "; the Base mode (256 tokens) achieves\u202f0.240."
    )
    assert [r["replaced_by"] for r in removed] == [", compared with", "", ", compared with", ""]
    assert removed[1]["removed"] == ", also lower than the baselines"


# ─────────────────────────────────────────────
# Correct comparisons survive; unclear ones stay unresolved
# ─────────────────────────────────────────────
@pytest.mark.parametrize(
    "answer",
    [
        "Gundam-M records 0.157, beating MinerU2.0's 0.238 and dots.ocr's 0.160 [G1].",
        "On English overall Gundam-M reaches 0.123, lower than all other baselines [G2].",
        "MinerU2.0 (0.133) and dots.ocr (0.125) trail Gundam-M, which records 0.123, better than both baselines [G2].",
        "On Chinese overall the Base mode reaches 0.240, better than MinerU-2.1.1 (0.244) [G1].",
    ],
)
def test_correct_comparisons_are_verified_and_left_alone(answer):
    found = verdicts(answer)
    assert found and all(v == "verified" for *_, v in found)
    assert sv2.remove_contradicted(answer, EVIDENCE) == (answer, [])


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        # "the baselines" with no row named before it
        ("On Chinese overall Base reaches 0.240, better than the baselines.", "targets unclear"),
        # "dots.ocr" fits two rows and no value tells them apart
        (
            "On Chinese overall Large reaches 0.208, ahead of dots.ocr and Gemini2.5-Pro, and better than those baselines.",
            "targets unclear",
        ),
        # a value of another experiment
        (
            "Base reaches 0.137 on English overall, better than Gemini2.5-Pro (0.212).",
            "values from different experiments",
        ),
        # outside the result rows, direction unknown
        ("FooNet reaches 0.5, outperforming BarNet (0.4).", "direction unknown"),
    ],
)
def test_unclear_comparisons_are_unresolved_never_verified(answer, reason):
    (c,) = sv2.comparison_report(answer, EVIDENCE)
    assert (c["verdict"], c["reason"]) == ("unresolved", reason)
    assert sv2.remove_contradicted(answer, EVIDENCE) == (answer, [])


def test_conflicting_values_and_unknown_direction_are_unresolved():
    conflict = (
        "[G1] acc on X (higher is better): **A: 0.5** | B: 0.4\n\n[G2] acc on X (higher is better): **A: 0.5** | B: 0.3"
    )
    (c,) = sv2.comparison_report("A reaches 0.5, outperforming B (0.4).", conflict)
    assert (c["verdict"], c["reason"]) == ("unresolved", "conflicting values")
    unknown = "[G1] acc on X (direction unknown; rows not ranked): **A: 0.5** | B: 0.4"
    (c,) = sv2.comparison_report("A reaches 0.5, outperforming B (0.4).", unknown)
    assert (c["verdict"], c["reason"]) == ("unresolved", "direction unknown")


def test_a_value_named_for_the_wrong_row_is_unresolved():
    (c,) = sv2.comparison_report("On Chinese overall Small reaches 0.240, better than MinerU-2.1.1 (0.244).", EVIDENCE)
    assert (c["verdict"], c["reason"]) == ("unresolved", "value is not the named row's")  # 0.240 is Base's


def test_a_count_after_the_comparison_word_is_not_its_value():
    # FYP-130 regression: "below 10\u00d7" compared the ratio; 60 % is a new statement, not the object
    assert sv2.comparison_report(CONCLUSION, "") == []
    assert verdicts("Precision falls below 10\u00d7 at 0.5, below the baseline (0.4).", "") == [
        ("0.5", "below", "contradicted")
    ]


# ─────────────────────────────────────────────
# answer_field: the facts in the prompt, a final recheck, the removal recorded
# ─────────────────────────────────────────────
def test_answer_field_gives_the_facts_and_removes_what_the_repair_left():
    llm = StubLLM({"text": [S4, S4]})
    answer, info = sv2.answer_field("comparisons", "q", "t", "DeepSeek-OCR", EVIDENCE, llm, verify=True)
    assert "COMPARISON FACTS" in llm.calls[0]["prompt"] and info["comparison_facts"].startswith("COMPARISON FACTS")
    assert "0.240 is not lower than dots.ocr †200dpi (0.16), MinerU2.0 (0.238)" in llm.calls[1]["prompt"]
    assert answer.endswith("achieves\u202f0.240.")
    cc = info["comparison_check"]
    assert len(cc["after_repair"]) == 1 and cc["removed"][0]["removed"] == ", still better than those baselines"
    assert cc["verified"] == 2 and cc["unresolved"] == [] and "left" not in cc
    assert info["unsupported_kept"] == []  # nothing marked: the clause is gone


def test_a_contradiction_the_repair_introduces_is_removed_too():
    first = "Gundam-M records 0.157 on Chinese overall [G1]."
    repaired = "Gundam-M records 0.157 on Chinese overall, worse than Gemini2.5-Pro (0.212) [G1]."
    llm = StubLLM({"text": [first.replace("0.157", "0.999"), repaired]})
    answer, info = sv2.answer_field("comparisons", "q", "t", "DeepSeek-OCR", EVIDENCE, llm, verify=True)
    assert answer == "Gundam-M records 0.157 on Chinese overall, compared with Gemini2.5-Pro (0.212) [G1]."
    assert info["comparison_check"]["removed"][0]["correct"] == [
        '"worse than" contradicts the numbers: 0.157 is not higher than 0.212 (lower is better)'
    ]


def test_other_fields_get_no_facts_block():
    llm = StubLLM({"text": "Fine."})
    _, info = sv2.answer_field("architecture", "q", "t", "DeepSeek-OCR", EVIDENCE, llm, verify=True)
    assert "COMPARISON FACTS" not in llm.calls[0]["prompt"] and "comparison_facts" not in info


# ─────────────────────────────────────────────
# Review cases
# ─────────────────────────────────────────────
def test_a_value_before_the_full_stop_is_read():
    answer = "The Base variant attains 0.137 [G2], which is lower (better) than MinerU2.0's 0.133 [G2]."
    assert verdicts(answer) == [("0.137", "lower (better) than", "contradicted")]
    out, _ = sv2.remove_contradicted(answer, EVIDENCE)
    assert out == "The Base variant attains 0.137 [G2], compared with MinerU2.0's 0.133 [G2]."
    ending = S4.replace("[G1];", "[G1].")
    assert [v for *_, v in verdicts(ending)] == ["verified", "verified", "contradicted"]


@pytest.mark.parametrize(
    "answer",
    [
        "The Gundam mode scores 0.157 under English and 0.133 under Chinese, which is the main claim;",
        "The precision of 97 is reported when the memory is below 10 GB, and it stays high;",
        "Generation costs $0.001 per video, matching the lowest-cost variants and far cheaper than A's $0.003.",
        # FYP-129 live run: the excepted row is not a target
        "On Chinese overall the Gundam mode scores 0.181, better than all except dots.ocr \u2020200dpi (0.16).",
    ],
)
def test_words_that_compare_something_else_make_no_claim(answer):
    assert sv2.comparison_report(answer, EVIDENCE) == []


def test_those_baselines_after_one_named_row_is_unclear():
    answer = (
        "The Base variant scores 0.137, worse than MinerU2.0's 0.133 and therefore worse than those baselines [G2]."
    )
    assert verdicts(answer) == [("0.137", "worse than", "verified"), ("0.137", "worse than", "unresolved")]


def test_better_against_a_value_of_another_experiment_is_not_judged():
    # "lower / higher" is false on the values alone; "better" needs both values in one experiment
    assert verdicts("Base reaches 0.137 on English overall, higher than Gemini2.5-Pro (0.212) [G1].") == [
        ("0.137", "higher than", "contradicted")
    ]
    (c,) = sv2.comparison_report("On edit distance 0.284 is better than 0.2 [G1].", EVIDENCE)
    assert (c["verdict"], c["reason"]) == ("unresolved", "values from different experiments")


def test_a_line_with_an_unreadable_row_is_not_read():
    assert (
        cf.comparison_groups("[G1] acc on X [Overall] (higher is better) (p.3): **A | B [Tokens=10]: 0.9** | C: 0.8")
        == []
    )


# ─────────────────────────────────────────────
# Owner's review: a named mode or condition must hold the value
# ─────────────────────────────────────────────
@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        # 0.157 is Gundam-M's; "DeepSeek-OCR" would name every mode, "Small" names one
        ("Chinese overall Small reaches 0.157, better than all other baselines.", "value is not the named row's"),
        (
            "Chinese overall DeepSeek-OCR Small reaches 0.157, beating Gemini2.5-Pro (0.212).",
            "value is not the named row's",
        ),
        # 0.137 and 0.148 are English rows; the sentence says Chinese
        ("Chinese overall Base reaches 0.137, lower than Gemini2.5-Pro (0.148).", "value not in the named experiment"),
        ("Chinese overall Base reaches 0.137, better than all other baselines.", "value not in the named experiment"),
    ],
)
def test_a_named_mode_or_condition_must_hold_the_value(answer, reason):
    (c,) = sv2.comparison_report(answer, EVIDENCE)
    assert (c["verdict"], c["reason"]) == ("unresolved", reason)


@pytest.mark.parametrize(
    "answer",
    [
        "On Chinese overall Gundam-M reaches 0.157, better than all other baselines.",
        "On English overall DeepSeek-OCR Small reaches 0.221, worse than Gemini2.5-Pro (0.148) [G2].",
        "English overall Base reaches 0.137, lower than Gemini2.5-Pro (0.148).",
    ],
)
def test_the_right_mode_and_condition_still_verify(answer):
    assert [v for *_, v in verdicts(answer)] == ["verified"]


@pytest.mark.parametrize(
    "answer",
    [
        "Chinese overall Gundam-M reaches 0.181, better than Gemini2.5-Pro (0.212).",
        "Chinese overall Gemini2.5-Pro scores 0.212, worse than Gundam-M (0.181).",
        "Chinese overall Gemini2.5-Pro (0.212) and MinerU2.0 (0.238) are baselines; "
        "Gundam-M reaches 0.181, better than both baselines.",
        "Chinese overall Gundam\u2011M reaches 0.181, better than Gemini2.5-Pro (0.212).",
    ],
)
def test_a_shorter_mode_name_inside_a_longer_one_does_not_own_the_value(answer):
    (c,) = sv2.comparison_report(answer, EVIDENCE)
    assert (c["verdict"], c["reason"]) == ("unresolved", "value is not the named row's")
    assert sv2.remove_contradicted(answer, EVIDENCE) == (answer, [])


def test_separately_named_modes_both_remain_available():
    group = cf.comparison_groups(EVIDENCE)[0]
    named = cf.named_rows(group.rows, "Gundam and Gundam-M")
    assert {cf.mode_name(row) for row in named} == {"Gundam", "Gundam-M"}
    assert {cf.mode_name(row) for row in cf.named_rows(group.rows, "Gundam-M")} == {"Gundam-M"}
    assert {cf.mode_name(row) for row in cf.named_rows(group.rows, "Gundam")} == {"Gundam"}


# ─────────────────────────────────────────────
# FYP-132: plural subjects, "all competitors" and superlatives (the writer comparison's after_s2 errors)
# ─────────────────────────────────────────────
FORMULA = (
    "edit distance on OmniDocBench [Chinese / formula] (lower is better) (p.11): **DeepSeek-OCR [Tokens=1853; "
    "Mode=Gundam-M †200dpi]: 0.377** | dots.ocr †200dpi [Tokens=5545]: 0.416 | **DeepSeek-OCR [Tokens=795; "
    "Mode=Gundam]: 0.432** | Qwen2.5-VL-72B [Tokens=3949]: 0.434 | Gemini2.5-Pro: 0.439 | Mathpix: 0.454 | "
    "**DeepSeek-OCR [Tokens=400; Valid Tokens=285; Mode=Large]: 0.461** | MonkeyOCR-1.2B: 0.464 | dots.ocr "
    "[Tokens=3949]: 0.468 | **DeepSeek-OCR [Tokens=256; Valid Tokens=182; Mode=Base]: 0.474** | **DeepSeek-OCR "
    "[Tokens=100; Mode=Small]: 0.53** | **DeepSeek-OCR [Tokens=64; Mode=Tiny]: 0.635**"
)
EVIDENCE3 = f"{EVIDENCE}\n\n[G3] {FORMULA}"
# the two after_s2 errors, as gpt-oss wrote them (non-breaking hyphens)
PLURAL = (
    "For Chinese‑overall edit distance the Gundam‑M mode records 0.157, the best among all rows, while the "
    "Base (0.240) and Large (0.208) settings are higher than dots.ocr †200dpi 0.160 yet lower than MinerU2.0 0.238 "
    "and the other baselines [G1]."
)
ALL_COMPETITORS = (
    "In the Chinese‑formula category Gundam‑M achieves 0.377, beating every other system; the Large variant "
    "(0.461) is lower than MonkeyOCR‑1.2B 0.464 and dots.ocr 0.468 but higher than the rest, and the Base (0.474) "
    "is worse than all competitors [G3]."
)


def test_each_of_several_listed_subjects_is_checked():
    got = verdicts(PLURAL, EVIDENCE3)
    assert ("0.240", "lower than", "contradicted") in got  # 0.240 is not below MinerU2.0's 0.238
    assert ("0.208", "lower than", "verified") in got
    assert ("0.240", "higher than", "verified") in got and ("0.208", "higher than", "verified") in got
    assert ("0.157", "the best", "verified") in got


def test_worse_than_all_competitors_counts_the_main_systems_other_modes():
    got = verdicts(ALL_COMPETITORS, EVIDENCE3)
    assert ("0.474", "worse than", "contradicted") in got  # Small (0.530) and Tiny (0.635) are worse
    (c,) = [x for x in sv2.comparison_contradictions(ALL_COMPETITORS, EVIDENCE3) if x["word"] == "worse than"]
    assert "DeepSeek-OCR (0.53), DeepSeek-OCR (0.635)" in c["correct"]


@pytest.mark.parametrize(
    "answer",
    [
        # the subjects are compared together: Small is not Tiny's competitor
        "In the Chinese‑formula category Gundam‑M (0.377) is best overall, whereas the Base (0.474) and smaller "
        "variants (Small 0.530, Tiny 0.635) are worse than every listed competitor [G3].",
        # "all other rows" after naming two rows: the rows not named
        "On English overall the Gundam‑M variant attains the lowest score of 0.123, beating every baseline, while "
        "the Gundam variant scores 0.127, which is slightly worse than dots.ocr †200dpi 0.125 but better than all "
        "other rows [G2].",
        # a plural verb is needed: with "beating" the nearest value is the subject
        "On Chinese formula Base scores 0.474 and Gundam-M 0.377, with Gundam-M beating Mathpix (0.454) [G3].",
        "On English overall Gundam-M is lower than all baselines, at 0.123 [G2].",
    ],
)
def test_correct_plural_and_all_comparisons_raise_no_contradiction(answer):
    assert sv2.comparison_contradictions(answer, EVIDENCE3) == []


@pytest.mark.parametrize(
    "answer, verdict, reason",
    [
        ("On English overall the Gundam-M mode records 0.123, the best among all rows [G2].", "verified", ""),
        ("On English overall the Base mode records 0.137, the best among all rows [G2].", "contradicted", ""),
        ("On English overall Gundam-M attains the lowest score of 0.123 [G2].", "verified", ""),
        ("On English overall dots.ocr attains the lowest edit distance of 0.125 [G2].", "contradicted", ""),
        ("On Chinese formula the Tiny mode has the highest edit distance of 0.635 [G3].", "verified", ""),
        ("On Chinese formula the Base mode records 0.474, the worst of all rows [G3].", "contradicted", ""),
        (
            "On English overall Base records 0.137, the best among the end-to-end models [G2].",
            "unresolved",
            "scoped superlative",
        ),
    ],
)
def test_superlatives_are_checked_against_every_row(answer, verdict, reason):
    (c,) = [x for x in sv2.comparison_report(answer, EVIDENCE3) if x.get("kind") == "superlative"]
    assert (c["verdict"], c["reason"]) == (verdict, reason)
    if verdict == "contradicted":
        assert "has" in c["correct"] and "contradicts the numbers" in c["correct"]


NEGATED = [
    "On Chinese overall Gundam does not have the lowest edit distance of 0.181 [G1].",
    "On Chinese overall Gundam never has the lowest edit distance of 0.181 [G1].",
    "On Chinese overall Gundam no longer has the lowest edit distance of 0.181 [G1].",
    "On Chinese overall Gundam doesn't have the lowest edit distance of 0.181 [G1].",
    "On Chinese overall Gundam doesn\u2019t have the lowest edit distance of 0.181 [G1].",
    "On Chinese overall the Gundam mode isn't the best, at 0.181 [G1].",
    "On Chinese overall the Gundam mode records 0.181, not the best of all rows [G1].",
    "On Chinese overall Gundam is strong but does not attain the best edit distance of 0.181 [G1].",
    # a parenthetical contrast does not end the negation, nor does "yet" after it
    "On Chinese overall Gundam does not, however, have the lowest edit distance of 0.181 [G1].",
    "On Chinese overall Gundam does not, though, have the lowest edit distance of 0.181 [G1].",
    "On Chinese overall Gundam does not, while using fewer tokens, have the lowest edit distance of 0.181 [G1].",
    "On Chinese overall Gundam does not yet have the lowest edit distance of 0.181 [G1].",
    "Although Gundam is strong on Chinese overall, it does not have the lowest edit distance of 0.181 [G1].",
]


@pytest.mark.parametrize("answer", NEGATED)
def test_a_negated_superlative_is_never_contradicted_or_removed(answer):
    # Gundam's 0.181 is not the lowest on Chinese overall: each sentence is right
    sups = [x for x in sv2.comparison_report(answer, EVIDENCE3) if x.get("kind") == "superlative"]
    assert all((c["verdict"], c["reason"]) == ("unresolved", "negated superlative") for c in sups)
    assert sv2.comparison_contradictions(answer, EVIDENCE3) == []
    assert sv2.remove_contradicted(answer, EVIDENCE3) == (answer, [])


def test_an_affirmed_superlative_after_a_contrast_is_still_checked():
    answer = "On Chinese overall Gundam is not the cheapest mode, but it has the lowest edit distance of 0.181 [G1]."
    (c,) = [x for x in sv2.comparison_report(answer, EVIDENCE3) if x.get("kind") == "superlative"]
    assert c["verdict"] == "contradicted"


@pytest.mark.parametrize(
    "scope",
    [
        "among all end-to-end models",
        "among all pipeline tools",
        "among all open-source models",
        "of all the end-to-end systems",
        "among every open-source model",
        "among all models under 1B parameters",
        "among all models of its size",
        # a restriction after a global-looking row noun, or after the word itself
        "among all models at the same parameter budget",
        "among all models on a single GPU",
        "among all models and pipelines under 1B parameters",
        "overall on a single GPU",
        "on a single GPU",
        "at the same parameter budget",
    ],
)
def test_all_does_not_make_a_restricted_superlative_global(scope):
    answer = f"On English overall Base records 0.137, the best {scope} [G2]."
    (c,) = [x for x in sv2.comparison_report(answer, EVIDENCE3) if x.get("kind") == "superlative"]
    assert (c["verdict"], c["reason"]) == ("unresolved", "scoped superlative")


@pytest.mark.parametrize(
    "scope",
    [
        "among all rows",
        "among all systems",
        "among all models",
        "of every row",
        "of all the other entries",
        "of all",
        "overall",
        "of all rows on this benchmark",
        "among all models on English overall",
        "among all models on OmniDocBench English overall",
    ],
)
def test_a_global_superlative_with_all_is_still_checked(scope):
    right = f"On English overall Gundam-M records 0.123, the best {scope} [G2]."
    wrong = f"On English overall Base records 0.137, the best {scope} [G2]."
    (c,) = [x for x in sv2.comparison_report(right, EVIDENCE3) if x.get("kind") == "superlative"]
    assert c["verdict"] == "verified"
    (c,) = [x for x in sv2.comparison_report(wrong, EVIDENCE3) if x.get("kind") == "superlative"]
    assert c["verdict"] == "contradicted"


@pytest.mark.parametrize(
    "tail, verdict",
    [
        ("on a single GPU", "unresolved"),
        ("at the same parameter budget", "unresolved"),
        ("on English overall", "contradicted"),
    ],
)
def test_a_restriction_after_the_value_scopes_the_superlative(tail, verdict):
    answer = f"Base attains the lowest edit distance of 0.137 {tail} [G2]."
    (c,) = [x for x in sv2.comparison_report(answer, EVIDENCE3) if x.get("kind") == "superlative"]
    assert c["verdict"] == verdict


@pytest.mark.parametrize("owner", ["its", "their", "DeepSeek-OCR's"])
def test_a_possessive_superlative_is_scoped(owner):
    # the best of one system's own rows, not of every row: the check cannot tell which rows "its" means
    answer = f"On English overall DeepSeek-OCR reaches {owner} best edit distance of 0.137 [G2]."
    (c,) = [x for x in sv2.comparison_report(answer, EVIDENCE3) if x.get("kind") == "superlative"]
    assert (c["verdict"], c["reason"]) == ("unresolved", "scoped superlative")


def test_second_best_is_not_a_superlative_claim():
    answer = "On English overall dots.ocr records 0.125, the second best of all rows [G2]."
    assert not [x for x in sv2.comparison_report(answer, EVIDENCE3) if x.get("kind") == "superlative"]


def test_answer_field_repairs_a_plural_subject_comparison():
    right = PLURAL.replace(
        "yet lower than MinerU2.0 0.238 and the other baselines", "while only Large is lower than MinerU2.0 0.238"
    )
    llm = StubLLM({"text": [PLURAL, right]})
    answer, info = sv2.answer_field("comparisons", "q", "t", "DeepSeek-OCR", EVIDENCE3, llm, verify=True)
    assert "0.240 is not lower than 0.238" in llm.calls[1]["prompt"]
    assert answer == right and info["comparison_check"]["after_repair"] == []


def test_a_surviving_superlative_is_cut_and_its_value_kept():
    wrong = "On English overall the Base mode records 0.137, the best among all rows [G2]."
    llm = StubLLM({"text": [wrong, wrong]})
    answer, info = sv2.answer_field("comparisons", "q", "t", "DeepSeek-OCR", EVIDENCE3, llm, verify=True)
    assert answer == "On English overall the Base mode records 0.137 [G2]."
    assert info["comparison_check"]["removed"][0]["removed"] == ", the best among all rows"


@pytest.mark.parametrize(
    "answer, reason",
    [
        (NEGATED[0], "negated superlative"),
        (
            "On Chinese overall Gundam does not, however, have the lowest edit distance of 0.181 [G1].",
            "negated superlative",
        ),
        ("On English overall Base records 0.137, the best among all end-to-end models [G2].", "scoped superlative"),
        (
            "On English overall Base records 0.137, the best among all models at the same parameter budget [G2].",
            "scoped superlative",
        ),
        (
            "On English overall Base records 0.137, the best among all models on a single GPU [G2].",
            "scoped superlative",
        ),
    ],
)
def test_answer_field_keeps_a_negated_or_scoped_superlative_verbatim(answer, reason):
    llm = StubLLM({"text": [answer]})
    out, info = sv2.answer_field("comparisons", "q", "t", "DeepSeek-OCR", EVIDENCE3, llm, verify=True)
    assert out == answer and len(llm.calls) == 1 and not info.get("repaired")
    cc = info["comparison_check"]
    assert cc["contradictions"] == [] and cc["after_repair"] == [] and cc["removed"] == [] and "left" not in cc
    assert [u["reason"] for u in cc["unresolved"] if u["targets"] == "every row"] == [reason]
    assert info["unsupported_kept"] == []
