"""
FYP-37: a table's per-row budget column (Tokens, Resolution) is carried into the setting of each score
from that row, next to the metric / language / category dimensions and the mode. Rows are DeepSeek-OCR's
Table 3 (`tests/fixtures/deepseek_table3_modes.json`); extraction is scripted.
"""

from __future__ import annotations

import kg_v2
import results_lookup as rl
from doc_utils import TableView
from results_settings import quantity_term, setting_matches
from tests.fixtures.fakes import neo4j_mock
from tests.fixtures.mode_tables import build_graph, table_schema, table_view

BLANK = {"metric": "", "dataset": "", "setting": "", "higher_is_better": "unknown"}


def _settings(rels, source="DeepSeek-OCR", metric_column="English / overall"):
    return {
        r["setting"]: r["value"]
        for r in rels
        if r["type"] == "SCORED_ON" and r["src"] == source and r["setting"].split("; ")[0] == metric_column
    }


def _meets(setting, term):
    return setting_matches(setting, quantity_term(term))


# ─────────────────────────────────────────────
# Table 3 end to end
# ─────────────────────────────────────────────
def test_every_row_carries_its_token_budget_and_its_mode():
    _, rels, _ = build_graph()
    got = _settings(rels)
    assert got["English / overall; Tokens=64; Mode=Tiny"] == "0.386"
    assert got["English / overall; Tokens=100; Mode=Small"] == "0.221"
    assert got["English / overall; Tokens=795; Mode=Gundam"] == "0.127"
    assert got["English / overall; Tokens=1853; Mode=Gundam-M †200dpi"] == "0.123"
    baselines = {r["setting"] for r in rels if r["src"] == "Nougat" and r["type"] == "SCORED_ON"}
    assert "English / overall; Tokens=2352" in baselines  # baselines carry theirs too
    assert not any("Tokens" in r["setting"] for r in rels if r["src"] == "GPT4o")  # "-": no budget


def test_small_matches_at_most_100_tokens_through_the_existing_matcher():
    _, rels, _ = build_graph()
    small = "English / overall; Tokens=100; Mode=Small"
    assert _meets(small, "at most 100 tokens") and _meets(small, "<100 tokens") and _meets(small, "under 100 tokens")
    assert _meets("English / overall; Tokens=64; Mode=Tiny", "at most 100 tokens")
    meeting = sorted(s for s in _settings(rels) if _meets(s, "at most 100 tokens"))
    assert [s.split("Mode=")[1] for s in meeting] == ["Small", "Tiny"]


def test_a_strict_bound_keeps_its_strictness():
    small = "English / overall; Tokens=100; Mode=Small"
    assert not _meets(small, "strictly under 100 tokens")
    assert not _meets(small, "more than 100 tokens")
    assert _meets("English / overall; Tokens=64; Mode=Tiny", "strictly under 100 tokens")
    assert _meets(small, "at least 100 tokens")


def test_language_and_metric_settings_stay_distinguishable():
    _, rels, _ = build_graph()
    small = {
        r["setting"]: (r["value"], r["tgt"])
        for r in rels
        if r["type"] == "SCORED_ON" and r["src"] == "DeepSeek-OCR" and "Mode=Small" in r["setting"]
    }
    assert small == {
        "English / overall; Tokens=100; Mode=Small": ("0.221", "edit distance"),
        "English / formula; Tokens=100; Mode=Small": ("0.373", "edit distance"),
        "Chinese / overall; Tokens=100; Mode=Small": ("0.284", "edit distance"),
    }


def test_the_chat_lookup_finds_the_budgeted_modes_by_number():
    _, rels, _ = build_graph()
    records = [
        {
            "model": r["src"],
            "metric": r["tgt"],
            "dataset": r["dataset"],
            "setting": r["setting"],
            "value": r["value"],
            "values": r["values"],
            "hib": r["higher_is_better"],
            "table": r["table"],
            "group": r["group"],
            "pages": r["pages"],
            "chunks": r["source_chunks"],
        }
        for r in rels
        if r["type"] == "SCORED_ON"
    ]
    driver, _ = neo4j_mock(lambda q, p: records)
    rows = rl.results_lookup(driver, model="DeepSeek-OCR", setting="at most 100 tokens")
    assert {r.setting for r in rows if "English / overall" in r.setting} == {
        "English / overall; Tokens=64; Mode=Tiny",
        "English / overall; Tokens=100; Mode=Small",
    }
    assert all(r.model == "DeepSeek-OCR" and r.source_chunks and r.table == "Table 3" for r in rows)
    assert not any("Mode=Base" in r.setting for r in rows)


# ─────────────────────────────────────────────
# Total vs valid counts
# ─────────────────────────────────────────────
def test_a_bracketed_count_the_caption_defines_becomes_a_separate_valid_count():
    _, rels, _ = build_graph()
    got = _settings(rels)
    base = "English / overall; Tokens=256; Valid Tokens=182; Mode=Base"
    assert got[base] == "0.137"
    assert got["English / overall; Tokens=400; Valid Tokens=285; Mode=Large"] == "0.138"
    # 256 is Base's budget, 182 its valid count: neither stands in for the other
    assert not _meets(base, "under 200 tokens") and _meets(base, "under 300 tokens")
    assert _meets(base, "under 200 valid tokens") and not _meets(base, "under 100 valid tokens")


def test_an_undefined_bracket_is_kept_as_printed_and_never_split():
    view = table_view()
    view.caption = "Table 3: Edit distances on OmniDocBench. Tokens is the number of vision tokens per page."
    _, rels, _ = build_graph(view)
    got = _settings(rels)
    assert got["English / overall; Tokens=256(182); Mode=Base"] == "0.137"
    assert not any("Valid" in s for s in got)
    assert kg_v2.budget_parts("Tokens", "256(182)") == ["Tokens=256(182)"]
    assert kg_v2.budget_parts("Tokens", "256 (182)", "valid") == ["Tokens=256", "Valid Tokens=182"]


def test_a_bracket_definition_must_name_the_column():
    view = table_view()
    view.caption = "Table 3: Values in parentheses represent valid pages."
    assert kg_v2.bracket_meaning(view, "Tokens") == ""
    view.caption = 'Table 3: Values in parentheses in the "Tokens" column represent valid tokens.'
    assert kg_v2.bracket_meaning(view, "Tokens") == "valid"
    view.caption, view.footnotes = "", ["Numbers in parentheses (Tokens) are valid."]
    assert kg_v2.bracket_meaning(view, "Vision Tokens") == "valid"


def test_valid_counts_meet_only_valid_queries():
    assert not _meets("Valid Tokens=182", "under 200 tokens")
    assert not _meets("Valid Vision Tokens=182", "under 200 tokens")
    assert _meets("Valid Tokens=182", "under 200 valid tokens")
    assert not _meets("Tokens=256", "under 200 valid tokens")
    assert _meets("Valid Tokens=182", "<= 200")  # a bare bound meets any unit


# ─────────────────────────────────────────────
# Generic budget columns
# ─────────────────────────────────────────────
def _generic(header, rows, kind="model", role="other"):
    paths = [["Method"], header, ["Params"], ["Pages"], ["Acc"]]
    view = TableView(
        ref="#/tables/0",
        label="Table 1",
        caption="Table 1: Accuracy on FooBench.",
        pages=[1],
        header_paths=paths,
        rows=rows,
        row_groups=[""] * len(rows),
    )
    cols = [
        {"index": 0, "role": "label", **BLANK},
        {"index": 1, "role": role, **BLANK},
        {"index": 2, "role": "other", **BLANK},
        {"index": 3, "role": "other", **BLANK},
        {"index": 4, "role": "metric", **BLANK, "metric": "accuracy", "higher_is_better": "yes"},
    ]
    return kg_v2.table_relations(
        {"row_kind": kind, "subject_model": "", "table_dataset": "FooBench", "columns": cols}, view, []
    )


def test_a_resolution_column_is_a_budget_too():
    rels = _generic(["Resolution"], [["A", "640×640", "7B", "12", "91.0"], ["B", "1024×1024", "7B", "9", "93.5"]])
    assert [(r["source"], r["setting"], r["value"]) for r in rels if r["relation"] == "SCORED_ON"] == [
        ("A", "Resolution=640×640", "91.0"),
        ("B", "Resolution=1024×1024", "93.5"),
    ]
    assert _meets("Resolution=640×640", "at most 1024 resolution")  # read by results_settings
    assert not _meets("Resolution=1024×1024", "under 640 resolution")


def test_only_budget_columns_join_the_setting():
    rels = _generic(["Budget (tokens)"], [["A", "128", "7B", "12", "91.0"]])
    assert rels[0]["setting"] == "Budget (tokens)=128"  # not Params=7B, not Pages=12
    assert _generic(["Year"], [["A", "2024", "7B", "12", "91.0"]])[0]["setting"] == ""


def test_only_descriptive_columns_are_read_as_budgets():
    # the model typed the column as a score: it stays a metric column's business, not a setting
    rels = _generic(["Tokens"], [["A", "128", "7B", "12", "91.0"]], role="setting_key")
    assert rels[0]["setting"] == "128"  # setting_key path, unchanged
    rels = _generic(["Tokens"], [["A", "128", "7B", "12", "91.0"]], role="metric")
    assert {r["target"] for r in rels if r["relation"] == "SCORED_ON"} == {"accuracy"}  # no metric needs the column


def test_rows_without_a_budget_value_have_no_budget_part():
    rels = _generic(["Tokens"], [["A", "-", "7B", "12", "91.0"], ["B", "", "7B", "12", "92.0"]])
    assert [r["setting"] for r in rels if r["relation"] == "SCORED_ON"] == ["", ""]


def test_the_metric_column_settings_survive_next_to_the_budget():
    col_settings = {c["setting"] for c in table_schema()["columns"] if c["role"] == "metric"}
    assert col_settings == {"English / overall", "English / formula", "Chinese / overall"}
    assert all(r["setting"].startswith(("English", "Chinese")) for r in build_graph()[1] if r["type"] == "SCORED_ON")
