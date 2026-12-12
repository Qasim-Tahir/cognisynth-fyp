"""
FYP-38: summarize_v2.comparison_tables aligns a paper's modes with the baselines of one benchmark column.
Rows come from DeepSeek-OCR's Table 3 run through the real graph assembly (FYP-36 / FYP-37), fed to the
function through the fake driver as the Cypher records it would return. Also the pure alignment helpers
in results_core.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import results_core as rc
import summarize_v2 as sv2
from tests.fixtures.fakes import cypher_calls, neo4j_mock
from tests.fixtures.mode_tables import build_graph


def records(rels, drop_row_setting=False):
    """What comparison_tables' query returns for the SCORED_ON edges of a graph payload."""
    return [
        {
            "model": r["src"],
            "metric": r["tgt"],
            "dataset": r["dataset"],
            "setting": r["setting"],
            "row_setting": "" if drop_row_setting else r.get("row_setting", ""),
            "value": r["value"],
            "hib": r["higher_is_better"],
            "ev": r["evidence"],
            "pages": r["pages"],
            "chunks": r["source_chunks"],
        }
        for r in rels
        if r["type"] == "SCORED_ON"
    ]


def tables(recs, primary="DeepSeek-OCR", **kw):
    driver, session = neo4j_mock(lambda q, p: recs)
    return sv2.comparison_tables(driver, primary, **kw), cypher_calls(session)


def rec(model, value, setting="", row="", metric="edit distance", dataset="OmniDocBench", hib="no", **kw):
    return {
        "model": model,
        "metric": metric,
        "dataset": dataset,
        "setting": setting,
        "row_setting": row,
        "value": value,
        "hib": hib,
        "ev": 1,
        "pages": [9],
        "chunks": [f"chunk_{model}"],
        **kw,
    }


def line_for(lines, head):
    return next(line for line in lines if line.startswith(head))


# ─────────────────────────────────────────────
# Table 3: modes against baselines
# ─────────────────────────────────────────────
def test_graph_edges_store_the_row_identity_next_to_the_setting():
    _, rels, _ = build_graph()
    small = next(r for r in rels if r["type"] == "SCORED_ON" and "Mode=Small" in r["setting"])
    assert small["setting"] == "English / overall; Tokens=100; Mode=Small"
    assert small["row_setting"] == "Tokens=100; Mode=Small"
    nougat = next(r for r in rels if r["src"] == "Nougat" and r["type"] == "SCORED_ON")
    assert nougat["row_setting"] == "Tokens=2352" and nougat["setting"] == "English / overall; Tokens=2352"
    gpt = next(r for r in rels if r["src"] == "GPT4o" and r["type"] == "SCORED_ON")
    assert gpt["row_setting"] == "" and gpt["setting"] == "English / overall"
    assert all(r["row_setting"] == "" for r in rels if r["type"] == "EVALUATED_ON")


def test_modes_and_baselines_form_one_cited_omnidocbench_english_overall_comparison():
    _, rels, _ = build_graph()
    lines, calls = tables(records(rels))
    line = line_for(lines, "edit distance on OmniDocBench [English / overall] (lower is better)")
    # best (lowest) first; every mode with its budget, every baseline with its own; values as printed
    assert line.split(": ", 1)[1].split(" | ") == [
        "**DeepSeek-OCR [Tokens=1853; Mode=Gundam-M †200dpi]: 0.123**",
        "dots.ocr †200dpi [Tokens=5545]: 0.125",
        "**DeepSeek-OCR [Tokens=795; Mode=Gundam]: 0.127**",
        "MinerU2.0 [Tokens=6790]: 0.133",
        "**DeepSeek-OCR [Tokens=256; Valid Tokens=182; Mode=Base]: 0.137**",
        "**DeepSeek-OCR [Tokens=400; Valid Tokens=285; Mode=Large]: 0.138**",
        "**DeepSeek-OCR [Tokens=100; Mode=Small]: 0.221**",
        "GPT4o: 0.233",
        "**DeepSeek-OCR [Tokens=64; Mode=Tiny]: 0.386**",
        "Nougat [Tokens=2352]: 0.452",
    ]
    assert line.endswith("0.452") and "(p.9)" in line
    # the cited chunks hold the rows behind the line: the Tiny row's and the Gundam-M row's chunks differ
    assert len(line.chunks) >= 2 and all(c.startswith("chunk_") for c in line.chunks)
    ((query, params),) = calls
    assert "row_setting" in query and params == {}  # nothing interpolated


def test_languages_and_columns_are_never_collapsed():
    _, rels, _ = build_graph()
    lines, _ = tables(records(rels))
    heads = [line.split(" (lower")[0] for line in lines]
    assert heads == [
        "edit distance on OmniDocBench [Chinese / overall]",
        "edit distance on OmniDocBench [English / overall]",
        "edit distance on OmniDocBench [English / formula]",
    ]
    english = line_for(lines, "edit distance on OmniDocBench [English / overall]")
    assert "0.123" in english and "0.157" not in english  # Gundam-M: English 0.123, Chinese 0.157
    formula = line_for(lines, "edit distance on OmniDocBench [English / formula]")
    assert "0.242" in formula and "0.123" not in formula


def test_the_primary_models_modes_survive_a_cut_to_max_models():
    _, rels, _ = build_graph()
    (line,) = [
        x
        for x in tables(records(rels), max_models=5)[0]
        if x.startswith("edit distance on OmniDocBench [English / overall]")
    ]
    rows = line.split(": ", 1)[1].split(" | ")
    assert sum(r.startswith("**DeepSeek-OCR") for r in rows) == 6  # every mode kept
    assert len(rows) == 6 + 3  # plus the best three others
    assert "Nougat [Tokens=2352]: 0.452" not in rows  # the worst baseline is cut


def test_a_graph_without_row_setting_claims_no_comparison_it_cannot_justify():
    _, rels, _ = build_graph()
    lines, _ = tables(records(rels, drop_row_setting=True))
    # Only Mode= counts as identity there, and every row's budget is still part of its setting: no
    # mode shares an experiment with a baseline, so nothing is aligned (and nothing is invented)
    assert lines == []


# ─────────────────────────────────────────────
# What must not align
# ─────────────────────────────────────────────
def test_conditions_printed_in_a_header_keep_experiments_apart():
    recs = [
        rec(
            "DeepSeek-OCR",
            "96.5%",
            "Vision Tokens=64; Text Tokens 600-700",
            metric="Precision",
            dataset="Fox",
            hib="yes",
        ),
        rec("OtherOCR", "90.0%", "Vision Tokens=64; Text Tokens 600-700", metric="Precision", dataset="Fox", hib="yes"),
        rec(
            "DeepSeek-OCR",
            "98.5%",
            "Vision Tokens=100; Text Tokens 600-700",
            metric="Precision",
            dataset="Fox",
            hib="yes",
        ),
        rec(
            "OtherOCR", "91.0%", "Vision Tokens=100; Text Tokens 600-700", metric="Precision", dataset="Fox", hib="yes"
        ),
        rec(
            "DeepSeek-OCR",
            "59.1%",
            "Vision Tokens=64; Text Tokens 1200-1300",
            metric="Precision",
            dataset="Fox",
            hib="yes",
        ),
    ]
    lines, _ = tables(recs)
    assert len(lines) == 2  # the 1200-1300 row has no partner
    assert {line.split(" (higher")[0] for line in lines} == {
        "Precision on Fox [Vision Tokens=64; Text Tokens 600-700]",
        "Precision on Fox [Vision Tokens=100; Text Tokens 600-700]",
    }
    assert all("59.1%" not in line and ("98.5%" in line) != ("96.5%" in line) for line in lines)


def test_metric_dataset_and_condition_must_all_match():
    recs = [
        rec("DeepSeek-OCR", "0.221", "English / overall; Tokens=100; Mode=Small", "Tokens=100; Mode=Small"),
        rec("Nougat", "0.452", "English / overall; Tokens=2352", "Tokens=2352"),
        rec("Nougat", "0.40", "English / overall; Tokens=2352", "Tokens=2352", dataset="Fox"),
        rec("Nougat", "0.30", "English / overall; Tokens=2352", "Tokens=2352", metric="precision"),
        rec("Nougat", "0.31", "Chinese / overall; Tokens=2352", "Tokens=2352"),
        rec("Nougat", "0.32", "English / formula; Tokens=2352", "Tokens=2352"),
    ]
    (line,) = tables(recs)[0]
    assert line.split(": ", 1)[1] == "**DeepSeek-OCR [Tokens=100; Mode=Small]: 0.221** | Nougat [Tokens=2352]: 0.452"


def test_a_primary_row_without_a_partner_in_its_experiment_makes_no_comparison():
    recs = [
        rec("DeepSeek-OCR", "0.221", "English / overall; Tokens=100; Mode=Small", "Tokens=100; Mode=Small"),
        rec("Nougat", "0.31", "Chinese / overall; Tokens=2352", "Tokens=2352"),
    ]
    assert tables(recs)[0] == []


def test_no_winner_is_claimed_when_the_direction_is_unknown_or_disagrees():
    unknown = [
        rec("DeepSeek-OCR", "0.9", "En; Mode=Small", "Mode=Small", hib="unknown"),
        rec("Nougat", "0.1", "En", "", hib="unknown"),
    ]
    (line,) = tables(unknown)[0]
    assert "direction unknown; rows not ranked" in line
    assert line.split(": ", 1)[1] == "**DeepSeek-OCR [Mode=Small]: 0.9** | Nougat: 0.1"  # input order, not ranked
    mixed = [
        rec("DeepSeek-OCR", "0.9", "En; Mode=Small", "Mode=Small", hib="yes"),
        rec("Nougat", "0.1", "En", "", hib="no"),
    ]
    (line,) = tables(mixed)[0]
    assert "rows disagree on direction; not ranked" in line and "better)" not in line
    assert line.split(": ", 1)[1].startswith("**DeepSeek-OCR")


def test_rows_of_different_tables_with_the_same_text_but_no_identity_stay_exact():
    recs = [rec("FooNet", "1", "dev"), rec("BarNet", "2", "Dev")]
    assert tables(recs, primary="FooNet")[0] == []  # case differs: as before


# ─────────────────────────────────────────────
# results_core helpers
# ─────────────────────────────────────────────
def test_split_row_identity_removes_each_listed_part_once():
    row = {"setting": "English / overall; Tokens=100; Mode=Small", "row_setting": "Tokens=100; Mode=Small"}
    assert rc.split_row_identity(row) == (["English / overall"], ["Tokens=100", "Mode=Small"])
    twice = {"setting": "Tokens=64; Text Tokens 600-700; Tokens=64", "row_setting": "Tokens=64"}
    assert rc.split_row_identity(twice) == (["Text Tokens 600-700", "Tokens=64"], ["Tokens=64"])
    assert rc.split_row_identity({"setting": "dev; N=6", "row_setting": ""}) == (["dev", "N=6"], [])
    assert rc.split_row_identity({"setting": "x; y", "row_setting": "z=1"}) == (["x", "y"], [])  # not in the setting


def test_a_mode_part_is_identity_even_without_row_setting():
    assert rc.split_row_identity({"setting": "English / overall; Mode=Tiny"}) == (["English / overall"], ["Mode=Tiny"])
    assert rc.split_row_identity({"setting": "Mode / Type Tiny"}) == (["Mode / Type Tiny"], [])  # Table 4 style


def test_comparison_key_and_label_and_direction():
    a = {"metric": "m", "dataset": "d", "setting": "En; Tokens=1; Mode=A", "row_setting": "Tokens=1; Mode=A"}
    b = {"metric": "m", "dataset": "d", "setting": "En; Tokens=9", "row_setting": "Tokens=9"}
    c = {"metric": "m", "dataset": "d", "setting": "En;  odd  spacing", "row_setting": ""}
    assert rc.comparison_key(a) == rc.comparison_key(b) == ("m", "d", "En")
    assert rc.comparison_key(c) == ("m", "d", "En;  odd  spacing")  # no identity: the setting as printed
    assert rc.identity_label(a) == "Tokens=1; Mode=A" and rc.identity_label(c) == ""
    assert list(rc.align_rows([a, b, c])) == [("m", "d", "En"), ("m", "d", "En;  odd  spacing")]
    assert rc.comparison_direction([{"hib": "yes"}, {"hib": "unknown"}]) == "yes"
    assert rc.comparison_direction([{"hib": "yes"}, {"hib": "no"}]) == "mixed"
    assert rc.comparison_direction([{"hib": "unknown"}]) == "unknown"
    assert rc.group_key(a) != rc.group_key(b)  # the exact grouping is unchanged


# ─────────────────────────────────────────────
# FYP-8 frozen-evidence regression: a qualifier in parentheses stays with its own number
# ─────────────────────────────────────────────
_FYP8 = json.loads((Path(__file__).parent.parent / "fixtures" / "summary_writer_fyp8.json").read_text())


def _deepseek_results_evidence() -> str:
    c = _FYP8["papers"]["deepseek"]["fields"]["results"]
    facts = [sv2.GraphFact(g["text"], g["chunks"]) for g in c["graph"]]
    return sv2.build_evidence(c["chunks"], c["figures"], facts)[0]


def test_the_recorded_100_tokens_285_valid_claim_is_a_definite_mismatch():
    evidence = _deepseek_results_evidence()
    assert "with 400 tokens (285 valid tokens" in evidence  # chunk_00056, the paper's own pairing
    answer = "With only 100 tokens (≈ 285 valid tokens) it rivals OCRFlux-3B (0.238) [E6]."
    mism, _ = sv2.row_check(answer, evidence, checker=None)  # deterministic: no judge needed
    hit = [m for m in mism if m["number"] == "285"]
    assert hit and "qualifies 400, not 100" in hit[0]["correct"]


def test_the_fyp8_recorded_results_answer_is_flagged():
    answer = _FYP8["papers"]["deepseek"]["fields"]["results"]["answer_before"]
    assert re.search(r"100\s*tokens\s*\(≈\s*285\s*valid", answer)  # gpt-oss writes U+202F spaces
    mism, _ = sv2.row_check(answer, _deepseek_results_evidence(), checker=None)
    assert any(m["number"] == "285" for m in mism)


@pytest.mark.parametrize(
    "answer",
    [
        "With 400 tokens (285 valid tokens) it is on par with the state of the art [E6].",
        "Requiring only 100 vision tokens (640 × 640 resolution), it surpasses GOT-OCR2.0 [E6].",
        "It is described in Table 3 (see p. 12) [E6].",  # no qualifier the evidence pairs with a number
        "The Tiny mode uses 64 tokens (3 crops) [E4].",  # small integers are not judged
    ],
)
def test_correct_or_unpaired_parentheses_are_not_flagged(answer):
    mism, _ = sv2.row_check(answer, _deepseek_results_evidence(), checker=None)
    assert not [m for m in mism if "qualifies" in (m.get("correct") or "")]


def test_numbers_inside_model_names_are_not_outer_numbers():
    assert sv2._paren_pairs("OCRFlux\u20113B (0.238) and GPT-4o (0.233) and Qwen2.5 (0.214)") == []


def test_paren_pairs_normalise_numbers_and_qualifiers():
    assert sv2._paren_pairs("400 tokens (≈ 285 valid) and 1,200 pages (about 30.50%)") == [
        ("400", "285", "400 tokens (≈ 285"),
        ("1200", "30.5", "1,200 pages (about 30.50"),
    ]
