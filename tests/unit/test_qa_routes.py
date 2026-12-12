"""
qa_routes with the fake driver: which questions are routed, the lookups they run, the [R#] lines
(rows, computed rankings and ablation differences), conflicts, caps, short slot terms, and the
QA_ROUTING switch. No LLM anywhere.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

import qa_routes as qr
from results_core import ResultRow, row_from_edge
from tests.fixtures.fakes import cypher_calls, neo4j_mock


def rec(model, value, metric="accuracy", dataset="MMLU", setting="5-shot", hib="yes", chunk="chunk_00040", **kw):
    return {
        "model": model,
        "metric": metric,
        "dataset": dataset,
        "setting": setting,
        "value": value,
        "values": [value],
        "hib": hib,
        "table": "Table 3",
        "group": "",
        "pages": [12],
        "chunks": [chunk],
        **kw,
    }


def row(model, value, metric="accuracy", dataset="MMLU", setting="5-shot", hib="yes", chunk="chunk_00040", **kw):
    return ResultRow(
        model=model,
        metric=metric,
        dataset=dataset,
        setting=setting,
        value=value,
        higher_is_better=hib,
        table="Table 3",
        pages=[12],
        source_chunks=[chunk],
        **kw,
    )


def plan(qtype="lookup", models=(), metrics=(), datasets=(), settings=(), full="", ablated=""):
    return SimpleNamespace(
        question_type=qtype,
        models=list(models),
        metrics=list(metrics),
        datasets=list(datasets),
        settings=list(settings),
        ablation=SimpleNamespace(full=full, ablated=ablated),
    )


def route(records, p, rows_by_query=None):
    driver, session = neo4j_mock(rows_by_query or (lambda q, params: records))
    return qr.route_question(driver, p, enabled=True), cypher_calls(session)


MMLU = [
    rec("FooNet", "88.5"),
    rec("BarNet", "87.1", chunk="chunk_00041"),
    rec("BazNet", "85.0"),
]


# ── switch and slot terms ────────────────────────────────────────────────────
@pytest.mark.parametrize(("value", "enabled"), [(None, True), ("1", True), ("0", False), ("off", False), ("No", False)])
def test_qa_routing_env_switch(monkeypatch, value, enabled):
    if value is not None:
        monkeypatch.setenv("QA_ROUTING", value)
    assert qr.routing_enabled() is enabled


def test_short_slot_terms_are_dropped_and_duplicates_merged():
    assert qr.slot_terms(["T5", " R ", "GPT-4o", "gpt 4o", '"MMLU"', "", None]) == ["GPT-4o", "MMLU"]
    assert qr.slot_terms("ab") == [] and qr.slot_terms(None) == []


def test_only_short_dataset_and_setting_terms_means_no_lookup_at_all():
    res, calls = route(MMLU, plan(datasets=["QA"], settings=["ab"]))
    assert calls == [] and not res.routed and res.summary()["route"] == "default"


def test_short_model_and_metric_terms_are_kept_for_an_exact_match():
    assert qr.slot_terms(["T5", "GPT-4o"], "models") == ["T5", "GPT-4o"]
    assert qr.slot_terms(["F1"], "metrics") == ["F1"]
    assert qr.slot_terms(["T5"], "datasets") == [] and qr.slot_terms(["T5"]) == []
    assert qr.slot_terms(["64", "<64", "ab"], "settings") == ["64", "<64"]  # quantities only


def test_short_terms_reach_the_cypher_parameters_only_as_exact_names():
    _, calls = route(MMLU, plan(models=["T5", "FooNet"], metrics=["F1"], datasets=["QA"]))
    ((query, params),) = calls
    assert params == {"models": ["foonet"], "models_exact": ["t5"], "metrics_exact": ["f1"], "limit": qr.LOOKUP_LIMIT}
    assert "IN $models_exact" in query and "IN $metrics_exact" in query and "$datasets" not in query


# ── not routed ───────────────────────────────────────────────────────────────
@pytest.mark.parametrize("qtype", ["factual", "other", None])
def test_non_numeric_questions_do_not_touch_the_results(qtype):
    res, calls = route(MMLU, plan(qtype, models=["FooNet"]))
    assert calls == [] and res.facts == [] and res.question_type == (qtype or "factual")


def test_routing_off_without_a_plan_or_without_a_driver():
    assert not qr.route_question(object(), plan(models=["FooNet"]), enabled=False).routed
    assert qr.route_question(object(), None, enabled=True).summary() == {
        "question_type": "factual",
        "route": "default",
        "enabled": True,
        "rows_found": 0,
        "rows": 0,
        "computed": 0,
    }
    assert not qr.route_question(None, plan(models=["FooNet"]), enabled=True).routed


def test_a_neo4j_error_falls_back_to_the_default_route():
    def boom(q, p):
        raise RuntimeError("connection refused")

    res, _ = route([], plan(models=["FooNet"]), rows_by_query=boom)
    assert not res.routed and res.route == "default"


def test_no_rows_found_is_the_default_route():
    res, calls = route([], plan(models=["QuxNet"]))
    assert len(calls) == 1 and not res.routed and res.summary()["rows_found"] == 0


# ── lookup ───────────────────────────────────────────────────────────────────
def test_lookup_turns_each_row_into_a_citable_line_with_its_source_chunks():
    res, calls = route(MMLU, plan(models=["FooNet"], metrics=["accuracy"], settings=["5-shot"]))
    ((_, params),) = calls  # "5-shot" is a quantity: matched by number after a broad read
    assert params == {"models": ["foonet"], "metrics": ["accuracy"], "limit": 200}
    assert res.route == "lookup" and res.rows_found == 3
    first = res.facts[0]
    assert first.kind == "row" and first.chunks == ["chunk_00040"]
    assert first.text == "FooNet — accuracy on MMLU (5-shot): 88.5 (higher is better; Table 3, p.12)"
    first.label = "R1"
    d = first.as_dict()
    assert d["label"] == "R1" and d["value"] == "88.5" and d["number"] == 88.5 and d["direction"] == "higher"
    assert d["source_chunks"] == ["chunk_00040"] and d["best"] is False  # lookup rows are not compared


def test_rows_in_the_context_are_capped_but_counted():
    many = [rec(f"Model{i:02d}", str(50 + i)) for i in range(20)]
    res, _ = route(many, plan(metrics=["accuracy"]))
    assert res.rows_found == 20 and len(res.facts) == qr.MAX_RESULT_ROWS
    assert res.summary()["rows"] == qr.MAX_RESULT_ROWS


def test_conflicting_rows_are_shown_as_conflicting():
    res, _ = route([rec("FooNet", "28.4", values=["28.4", "29.0"])], plan(models=["FooNet"]))
    (fact,) = res.facts
    assert "conflict: multiple_values: 28.4 | 29.0" in fact.text
    assert fact.text.endswith("— conflicting observations, report every value")
    assert fact.as_dict()["conflicts"] == ["multiple_values: 28.4 | 29.0"]


# ── comparison ───────────────────────────────────────────────────────────────
def test_comparison_ranks_each_group_in_code_and_marks_the_best():
    res, _ = route(MMLU, plan("comparison", metrics=["accuracy"]))
    assert res.route == "comparison"
    computed, *rows = res.facts
    assert computed.kind == "comparison"
    assert computed.text == (
        "Ranking (computed) on accuracy on MMLU (5-shot), higher is better: "
        "FooNet 88.5 > BarNet 87.1 > BazNet 85.0. Best: FooNet."
    )
    assert computed.chunks == ["chunk_00040", "chunk_00041"]  # union of the rows' sources
    assert [f.kind for f in rows] == ["row"] * 3 and rows[0].as_dict()["best"] is True
    d = computed.as_dict()
    assert d["best"] == ["FooNet"] and d["ranked"] is True
    assert [r["model"] for r in d["values"]] == ["FooNet", "BarNet", "BazNet"]


def test_comparison_lower_is_better_and_ties():
    recs = [rec(m, v, metric="edit distance", dataset="Fox", setting="", hib="no") for m, v in
            [("A", "0.07"), ("B", "0.05"), ("C", "0.050")]]  # fmt: skip
    res, _ = route(recs, plan("comparison", metrics=["edit distance"]))
    assert res.facts[0].text == (
        "Ranking (computed) on edit distance on Fox, lower is better: B 0.05 = C 0.050 < A 0.07. Best: B, C."
    )


def test_comparison_without_a_known_direction_lists_values_unranked():
    recs = [rec("A", "3.1", hib="unknown"), rec("B", "2.0", hib="unknown"), rec("C", "n/a", hib="unknown")]
    res, _ = route(recs, plan("comparison", models=["Net"]))
    assert res.facts[0].text == (
        "Values on accuracy on MMLU (5-shot) (not ranked: the metric direction is unknown or mixed): A 3.1, B 2.0. "
        "Not numeric: C 'n/a'."
    )
    assert res.facts[0].as_dict()["best"] == [] and res.facts[0].as_dict()["ranked"] is False


def test_comparison_with_a_conflict_reports_both_values():
    recs = [rec("A", "88.5"), rec("B", "87.1", values=["87.1", "86.9"])]
    res, _ = route(recs, plan("comparison", metrics=["accuracy"]))
    assert res.facts[0].text.endswith("Conflicting observations (B: multiple_values: 87.1 | 86.9); report every value.")


def test_a_single_row_comparison_has_nothing_to_compute():
    res, _ = route([rec("A", "88.5")], plan("comparison", models=["A-Net"]))
    assert [f.kind for f in res.facts] == ["row"] and res.route == "comparison"


# ── ablation ─────────────────────────────────────────────────────────────────
ABLATION = [
    rec("FooNet", "88.5"),
    rec("FooNet w/o MoE", "85.2", chunk="chunk_00052"),
    rec("FooNet", "0.05", metric="edit distance", dataset="Fox", setting="test", hib="no"),
    rec("FooNet w/o MoE", "0.07", metric="edit distance", dataset="Fox", setting="test", hib="no"),
]


def test_ablation_difference_is_computed_in_code_higher_and_lower_is_better():
    res, calls = route(ABLATION, plan("ablation", full="FooNet", ablated="FooNet w/o MoE"))
    assert calls[0][1]["models"] == ["foonet", "foonetw/omoe"] and len(calls) == 1
    mmlu, fox = res.facts[:2]
    assert mmlu.text == (
        "Ablation (computed) on accuracy on MMLU (5-shot): from FooNet (88.5) to FooNet w/o MoE (85.2), "
        "a change of -3.3 (-3.7% relative); higher is better, so the ablated variant is worse."
    )
    assert mmlu.chunks == ["chunk_00040", "chunk_00052"]
    d = mmlu.as_dict()
    assert d["absolute"] == -3.3 and d["relative"] == -3.7 and d["effect"] == "worse"
    assert d["model_full"] == "FooNet" and d["model_ablated"] == "FooNet w/o MoE"
    assert fox.text == (
        "Ablation (computed) on edit distance on Fox (test): from FooNet (0.05) to FooNet w/o MoE (0.07), "
        "a change of +0.02 (+40.0% relative); lower is better, so the ablated variant is worse."
    )
    assert res.route == "ablation" and res.summary()["computed"] == 2 and not res.note


@pytest.mark.parametrize(
    ("full", "ablated", "hib", "absolute", "relative", "effect"),
    [
        ("88.5", "85.2", "yes", "-3.3", -3.7, "worse"),
        ("0.138", "0.2", "no", "+0.062", 44.9, "worse"),
        ("12.0%", "12.40%", "yes", "+0.40", 3.3, "better"),
        ("10", "7", "no", "-3", -30.0, "better"),
        ("0", "1.5", "yes", "+1.5", None, "better"),  # no relative change from zero
        ("-2.0", "1.0", "yes", "+3.0", None, "better"),  # sign change: no relative change
        ("5.0", "5.0", "unknown", "0", 0.0, "unchanged"),
        ("2.0", "3.0", "unknown", "+1.0", 50.0, None),  # no direction, no verdict
        ("1.4×10^{20}", "2.8×10^{20}", "no", "+1.4e+20", 100.0, "worse"),
    ],
)
def test_ablation_change_arithmetic(full, ablated, hib, absolute, relative, effect):
    change = qr.ablation_change(row("X", full, hib=hib), row("X w/o Y", ablated, hib=hib))
    assert change["absolute_text"] == absolute and change["relative"] == relative and change["effect"] == effect


def test_ablation_change_needs_two_numbers():
    assert qr.ablation_change(row("X", "n/a"), row("X w/o Y", "3.0")) is None


def test_ablation_without_a_pair_shows_rows_and_says_nothing_was_computed():
    recs = [rec("FooNet", "88.5"), rec("FooNet w/o MoE", "70.1", dataset="GSM8K")]  # different datasets
    res, calls = route(recs, plan("ablation", full="FooNet", ablated="FooNet w/o MoE"))
    assert len(calls) == 2  # models first, then the settings
    assert [f.kind for f in res.facts] == ["row", "row"] and res.route == "ablation"
    assert res.note.startswith("No numeric full/ablated pair ('FooNet' vs 'FooNet w/o MoE')")


def test_ablation_variant_in_the_setting_is_found_by_the_second_lookup():
    by_setting = [rec("FooNet", "88.5", setting="full"), rec("FooNet", "84.0", setting="w/o MoE", chunk="chunk_00060")]

    def rows(q, params):
        return by_setting if params.get("settings") == ["full", "w/omoe"] else []

    res, calls = route([], plan("ablation", full="full", ablated="w/o MoE", datasets=["MMLU"]), rows_by_query=rows)
    assert calls[0][1] == {"models": ["full", "w/omoe"], "datasets": ["mmlu"], "limit": 200}
    assert calls[1][1] == {"settings": ["full", "w/omoe"], "datasets": ["mmlu"], "limit": 200}
    assert res.facts[0].text == (
        "Ablation (computed) on accuracy on MMLU: from FooNet [full] (88.5) to FooNet [w/o MoE] (84.0), "
        "a change of -4.5 (-5.1% relative); higher is better, so the ablated variant is worse."
    )


def test_ablation_pairs_prefer_the_same_setting_and_the_exact_name():
    rows = [
        row("FooNet-Large", "90.0"),
        row("FooNet", "88.5"),
        row("FooNet", "80.0", setting="0-shot"),
        row("FooNet w/o MoE", "85.2"),
    ]
    ((full, abl),) = qr.ablation_pairs(rows, "FooNet", "FooNet w/o MoE")
    assert (full.value, abl.value) == ("88.5", "85.2")


def test_a_variant_in_the_setting_pairs_with_the_same_model():
    rows = [
        row("BarNet", "90.0", setting="full"),
        row("FooNet", "88.5", setting="full"),
        row("FooNet", "84.0", setting="w/o MoE"),
    ]
    ((full, abl),) = qr.ablation_pairs(rows, "full", "w/o MoE")
    assert (full.model, full.value, abl.value) == ("FooNet", "88.5", "84.0")

    fact = qr.ablation_fact(row("FooNet", "n/a"), row("FooNet w/o MoE", "84.0"))
    assert fact is None  # nothing to subtract


def test_ablation_with_a_conflict_flags_it():
    rows = [row("FooNet", "88.5", conflicts=["multiple_values: 88.5 | 88.1"]), row("FooNet w/o MoE", "85.2")]
    fact = qr.ablation_fact(*qr.ablation_pairs(rows, "FooNet", "FooNet w/o MoE")[0])
    assert fact.text.endswith("Conflicting observations (FooNet: multiple_values: 88.5 | 88.1); report every value.")


def test_ablation_without_both_names_reads_the_pair_off_the_rows():
    # The plan named one side only; "FooNet w/o MoE" minus its removal is the stored "FooNet".
    res, _ = route(ABLATION, plan("ablation", models=["FooNet"], full="FooNet", ablated=""))
    assert res.route == "ablation" and any(f.kind == "ablation" for f in res.facts)
    assert "from FooNet (88.5) to FooNet w/o MoE (85.2), a change of -3.3" in res.facts[0].text


def test_ablation_without_names_or_a_removal_in_the_rows_is_a_plain_lookup():
    res, calls = route(MMLU, plan("ablation", models=["FooNet"]))
    assert len(calls) == 1 and res.route == "lookup" and all(f.kind == "row" for f in res.facts)


def test_ablation_inferred_from_a_setting_part_that_adds_a_removal():
    # Paper2Video Table 4: the variant is printed in the setting, "Method PaperTalker (w/o Cursor)".
    cursor = [
        rec("PaperTalker", "0.633", setting="cursor ablation; Method PaperTalker", dataset=""),
        rec("PaperTalker", "0.084", setting="cursor ablation; Method PaperTalker (w/o Cursor)", dataset=""),
    ]
    assert qr.inferred_ablation([row_from_edge(r) for r in cursor]) == (
        "Method PaperTalker",
        "Method PaperTalker (w/o Cursor)",
    )
    res, _ = route(cursor, plan("ablation", metrics=["accuracy"], settings=["cursor ablation"]))
    assert res.route == "ablation"
    assert "a change of -0.549" in res.facts[0].text and res.facts[0].data["absolute"] == -0.549


# ── settings by number and unit (FYP-23) ─────────────────────────────────────
# DeepSeek-OCR rows as the round-4 graph stores them (Table 2 on Fox, p.10, and a sentence of
# the abstract), plus a 256-token setting and a Table 3 row that the condition must leave out.
def ds(setting, value, metric="Precision", dataset="Fox", hib="yes", chunk="chunk_00041", table="Table 2", **kw):
    return rec("DeepSeek-OCR", value, metric=metric, dataset=dataset, setting=setting, hib=hib, chunk=chunk,
               table=table, pages=[10], **kw)  # fmt: skip


DEEPSEEK = [
    ds("Vision Tokens=64; Text Tokens 600-700", "96.5%"),
    ds("Vision Tokens=100; Text Tokens 600-700", "98.5%"),
    ds("Vision Tokens=256; Text Tokens 600-700", "99.1%"),  # over the budget
    ds("Vision Tokens=64; Text Tokens 700-800", "93.8%"),
    ds("Vision Tokens=100; Text Tokens 700-800", "97.3%"),
    ds("100 vision tokens", "98.5%", dataset="", hib="unknown", chunk="chunk_00003", table=""),
    ds("English / overall", "0.127", metric="edit distance", dataset="OmniDocBench", hib="no", chunk="chunk_00052"),
]


@pytest.mark.parametrize("term", ["<100 tokens", "under 100 tokens", "under 100 vision tokens", "100 tokens or fewer"])
def test_best_under_100_tokens_end_to_end(term):
    """ "Which mode scored best under 100 tokens?", as the plan call slots it."""
    res, calls = route(DEEPSEEK, plan("comparison", settings=[term]))
    ((query, params),) = calls
    assert params == {"limit": qr.LOOKUP_LIMIT} and "=~ '(?s).*[0-9].*'" in query
    assert res.route == "comparison" and res.rows_found == 5
    computed = [f for f in res.facts if f.kind == "comparison"]
    rows = [f for f in res.facts if f.kind == "row"]
    assert [f.kind for f in res.facts] == ["comparison"] * 2 + ["row"] * 5  # computed lines first
    # only the <=100-token settings, the 100-token ones included
    assert all("256" not in f.text and "English" not in f.text for f in res.facts)
    assert {r.rows[0].setting for r in rows} == {
        "100 vision tokens",
        "Vision Tokens=64; Text Tokens 600-700",
        "Vision Tokens=100; Text Tokens 600-700",
        "Vision Tokens=64; Text Tokens 700-800",
        "Vision Tokens=100; Text Tokens 700-800",
    }
    # one ranking per text-token range: the settings differ only in the vision tokens
    assert computed[0].text == (
        f"Ranking (computed) on Precision on Fox, across settings matching {term!r}, higher is better: "
        "DeepSeek-OCR [Vision Tokens=100; Text Tokens 600-700] 98.5% > "
        "DeepSeek-OCR [Vision Tokens=64; Text Tokens 600-700] 96.5%. "
        "Best: DeepSeek-OCR [Vision Tokens=100; Text Tokens 600-700]. Difference (computed): DeepSeek-OCR [Vision Tokens=100; Text Tokens 600-700] minus "
        "DeepSeek-OCR [Vision Tokens=64; Text Tokens 600-700] = +2.0 (+2.1% relative to "
        "DeepSeek-OCR [Vision Tokens=64; Text Tokens 600-700]); DeepSeek-OCR [Vision Tokens=64; Text Tokens 600-700] "
        "minus DeepSeek-OCR [Vision Tokens=100; Text Tokens 600-700] = -2.0 (-2.0% relative to "
        "DeepSeek-OCR [Vision Tokens=100; Text Tokens 600-700])."
    )
    assert "[Vision Tokens=100; Text Tokens 700-800] 97.3% > " in computed[1].text
    assert computed[0].chunks == ["chunk_00041"]
    d = computed[0].as_dict()
    assert d["across"] == repr(term) and d["ranked"] is True and d["setting"] == ""
    assert d["best"] == ["DeepSeek-OCR [Vision Tokens=100; Text Tokens 600-700]"]
    assert [(v["setting"], v["best"]) for v in d["values"]] == [
        ("Vision Tokens=100; Text Tokens 600-700", True),
        ("Vision Tokens=64; Text Tokens 600-700", False),
    ]
    assert not any(r.best for f in rows for r in f.rows)  # one row per setting: nothing to mark there


def test_strictly_under_100_tokens_keeps_only_the_64_token_settings():
    res, _ = route(DEEPSEEK, plan("comparison", settings=["strictly under 100 tokens"]))
    assert res.rows_found == 2 and all(f.kind == "row" for f in res.facts)  # one setting per range: no ranking
    assert {f.rows[0].setting for f in res.facts} == {
        "Vision Tokens=64; Text Tokens 600-700",
        "Vision Tokens=64; Text Tokens 700-800",
    }


def test_at_least_n_tokens_ranks_the_settings_above_the_bound():
    res, _ = route(DEEPSEEK, plan("comparison", settings=["at least 100 vision tokens"]))
    first = res.facts[0]
    assert first.kind == "comparison" and first.text.startswith(
        "Ranking (computed) on Precision on Fox, across settings matching 'at least 100 vision tokens', "
        "higher is better: DeepSeek-OCR [Vision Tokens=256; Text Tokens 600-700] 99.1% > "
        "DeepSeek-OCR [Vision Tokens=100; Text Tokens 600-700] 98.5%."
    )
    assert all("Vision Tokens=64" not in f.text for f in res.facts)


def test_models_in_one_filtered_setting_are_still_ranked_against_each_other():
    recs = [
        rec("Tiny", "0.386", metric="edit distance", dataset="OmniDocBench", setting="64 tokens", hib="no"),
        rec("SmolTiny", "0.402", metric="edit distance", dataset="OmniDocBench", setting="64 tokens", hib="no"),
        rec("Base", "0.137", metric="edit distance", dataset="OmniDocBench", setting="256 tokens", hib="no"),
    ]
    res, _ = route(recs, plan("comparison", metrics=["edit distance"], settings=["≤ 100 tokens"]))
    (computed,) = [f for f in res.facts if f.kind == "comparison"]  # one setting: no ranking across settings
    assert computed.text == (
        "Ranking (computed) on edit distance on OmniDocBench (64 tokens), lower is better: "
        "Tiny 0.386 < SmolTiny 0.402. Best: Tiny. Difference (computed): Tiny minus SmolTiny = -0.016 "
        "(-4.0% relative to SmolTiny); SmolTiny minus Tiny = +0.016 (+4.1% relative to Tiny)."
    )
    assert computed.as_dict()["values"][0] == {
        "model": "Tiny", "setting": "64 tokens", "value": "0.386", "number": 0.386, "best": True,
    }  # fmt: skip
    assert res.rows_found == 2


def test_across_settings_without_a_direction_lists_the_values():
    recs = [
        ds("64 vision tokens", "19.7x", metric="Compression", dataset="", hib="unknown"),
        ds("100 vision tokens", "12.6x", metric="Compression", dataset="", hib="unknown"),
    ]
    res, _ = route(recs, plan("comparison", settings=["<100 tokens"]))
    assert res.facts[0].text == (
        "Values on Compression, across settings matching '<100 tokens' (not ranked: the metric direction is "
        "unknown or mixed): DeepSeek-OCR [100 vision tokens] 12.6x, DeepSeek-OCR [64 vision tokens] 19.7x."
    )


def test_a_lookup_with_a_condition_lists_rows_without_rankings():
    res, _ = route(DEEPSEEK, plan("lookup", settings=["<100 tokens"]))
    assert res.route == "lookup" and [f.kind for f in res.facts] == ["row"] * 5


def test_setting_comparison_facts_ignore_substring_terms():
    rows = [row("A", "1", setting="5-shot"), row("B", "2", setting="0-shot")]
    assert qr.setting_comparison_facts(rows, ["dev", "Tiny (64 tokens)"]) == []
    (fact,) = qr.setting_comparison_facts(rows, ["at most 5 shot"])
    assert fact.text.startswith("Ranking (computed) on accuracy on MMLU, across settings matching 'at most 5 shot'")


def test_setting_comparison_ranks_each_table_3_column_apart():
    """FYP-68: `English / overall; Tokens=100; Mode=Small` meets Chinese / overall and the other
    columns only through the Tokens quantity; the column is a condition, Mode is row identity."""
    from tests.fixtures.mode_tables import build_graph
    from tests.unit.test_summarize_v2_comparisons import records

    _, rels, _ = build_graph()
    recs = [{**r, "model": r["model"], "hib": r["hib"], "pages": [9], "chunks": r["chunks"]} for r in records(rels)]
    res, _ = route(recs, plan("comparison", settings=["under 100 tokens"]))
    ranked = [f for f in res.facts if f.kind == "comparison"]
    assert ranked, "no computed ranking"
    for f in ranked:
        assert len({s.split(";")[0] for s in _settings_of(f)}) == 1, f.text
    columns = {next(iter(_settings_of(f))).split(";")[0] for f in ranked}
    assert {"English / overall", "Chinese / overall"} <= columns
    english = next(f for f in ranked if "English / overall" in f.text)
    assert "Mode=Tiny" in english.text and "Mode=Small" in english.text


def _settings_of(fact):
    import re

    return re.findall(r"\[([^\]]*)\]", fact.text)


@pytest.mark.parametrize("setting", ["0-shot", "5-shot; split=test", "5-shot; Tokens=200"])
def test_ablation_withholds_delta_for_incompatible_conditions(setting):
    rows = [row("FooNet", "88.5"), row("FooNet w/o MoE", "85.2", setting=setting)]
    assert qr.ablation_pairs(rows, "FooNet", "FooNet w/o MoE") == []
    assert qr.ablation_fact(*rows) is None


def test_ablation_normalizes_condition_order_and_quantity_spelling():
    rows = [
        row("FooNet", "88.5", setting="5-shot; Tokens=100; split=test"),
        row("FooNet w/o MoE", "85.2", setting="split=test; 100 tokens; 5 shot"),
    ]
    assert len(qr.ablation_pairs(rows, "FooNet", "FooNet w/o MoE")) == 1
    assert qr.ablation_fact(*rows).data["absolute"] == -3.3


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("full; with 5 shots", "w/o MoE; with 0 shots"),
        ("full; with 100 tokens", "w/o MoE; with 200 tokens"),
        ("full; with split=test", "w/o MoE; with split=dev"),
        ("with AdamW", "without MoE"),
    ],
)
def test_ablation_factor_does_not_strip_experimental_conditions(a, b):
    assert not qr.ablation_compatible(row("FooNet", "88.5", setting=a), row("FooNet", "85.2", setting=b))


@pytest.mark.parametrize("setting", ["", "unknown", "n/a", "unspecified"])
def test_ablation_withholds_delta_when_both_conditions_are_unknown(setting):
    assert not qr.ablation_compatible(
        row("FooNet", "88.5", setting=setting), row("FooNet w/o MoE", "85.2", setting=setting)
    )


def test_ablation_keeps_text_conditions_inside_a_quantity_clause():
    assert not qr.ablation_compatible(
        row("FooNet", "88.5", setting="5-shot English"), row("FooNet w/o MoE", "85.2", setting="5-shot Chinese")
    )


def test_two_row_comparison_states_the_difference_computed_in_code():
    # pacbayes Table 4: "how much larger is the stochastic bound than the deterministic one"
    rows = [row("Ours - det", "9.93 ± 1.67", metric="DP", dataset="GERMAN", setting="DP; GENDER", hib="no"),
            row("Ours - sto", "27.77 ± 0.63", metric="DP", dataset="GERMAN", setting="DP; GENDER", hib="no")]  # fmt: skip
    (fact,) = qr.comparison_facts(rows)
    assert fact.text.endswith(
        "Difference (computed): Ours - det minus Ours - sto = -17.84 (-64.2% relative to Ours - sto); "
        "Ours - sto minus Ours - det = +17.84 (+179.7% relative to Ours - det)."
    )
    assert fact.data["difference"] == -17.84 and fact.data["relative"] == -64.2
    assert qr.validate_computed_fact(fact)  # recomputed from the rows, difference included


def test_no_difference_for_three_rows_or_mixed_units():
    three = [row("A", "1.0"), row("B", "2.0"), row("C", "3.0")]
    (fact,) = qr.comparison_facts(three)
    assert "Difference" not in fact.text and "difference" not in fact.data
    (fact,) = qr.comparison_facts([row("A", "91%"), row("B", "0.90")])
    assert "Difference" not in fact.text and "difference" not in fact.data


def test_a_setting_worded_unlike_any_row_is_dropped_on_a_second_read():
    edges = [rec("Ours - det", "9.93", metric="DP", dataset="GERMAN", setting="DP; GENDER", hib="no"),
             rec("Ours - sto", "27.77", metric="DP", dataset="GERMAN", setting="DP; GENDER", hib="no")]  # fmt: skip
    driver, session = neo4j_mock(lambda q, p: [] if "settings" in p else edges)
    plan = SimpleNamespace(question_type="comparison", models=["Ours - sto", "Ours - det"], metrics=["DP"],
                           datasets=["GERMAN"], settings=["gender as sensitive attribute"], ablation=None)  # fmt: skip
    result = qr.route_question(driver, plan, enabled=True)
    first, second = cypher_calls(session)
    assert "settings" in first[1] and "settings" not in second[1] and second[1]["datasets"] == ["german"]
    assert result.route == "comparison" and result.rows_found == 2
    assert "gender as sensitive attribute" in result.note and "own setting" in result.note
    assert "Difference (computed): Ours - det minus Ours - sto = -17.84" in result.facts[0].text


def test_no_second_read_when_the_settings_were_the_only_filter():
    driver, session = neo4j_mock(lambda q, p: [])
    plan = SimpleNamespace(
        question_type="lookup", models=[], metrics=[], datasets=[], settings=["5-shot"], ablation=None
    )
    assert not qr.route_question(driver, plan, enabled=True).routed
    assert len(cypher_calls(session)) == 1


def test_a_comparison_naming_some_models_also_ranks_the_whole_group():
    # Attention Table 2: "by how much does Transformer (big) beat the best earlier model?" names only
    # the Transformers; the ranking must also include MoE, the row the answer is about.
    table = [rec("Transformer (big)", "28.4", metric="BLEU", dataset="EN-DE", setting=""),
             rec("Transformer (base)", "27.3", metric="BLEU", dataset="EN-DE", setting=""),
             rec("MoE", "26.03", metric="BLEU", dataset="EN-DE", setting="", chunk="chunk_00035"),
             rec("ConvS2S", "25.16", metric="BLEU", dataset="EN-DE", setting="")]  # fmt: skip

    def by_query(q, params):
        named = params.get("models", []) + params.get("models_exact", [])
        return [r for r in table if not named or any(n in r["model"].lower().replace(" ", "") for n in named)]

    res, calls = route(
        table, plan("comparison", models=["Transformer"], metrics=["BLEU"], datasets=["EN-DE"]), by_query
    )
    whole, named, *_ = [f for f in res.facts if f.kind == "comparison"] + [None]
    assert whole.text.startswith("Ranking (computed) on BLEU on EN-DE, higher is better: Transformer (big) 28.4 > ")
    assert "MoE 26.03 > ConvS2S 25.16" in whole.text and "chunk_00035" in whole.chunks
    assert "MoE" not in named.text  # the named rows' own ranking is kept
    assert len(calls) == 2 and "models" not in calls[1][1]  # the second read is by metric and dataset only


def test_no_whole_group_read_without_named_models_or_without_a_scope():
    _, calls = route(MMLU, plan("comparison", metrics=["accuracy"]))
    assert len(calls) == 1
    _, calls = route(MMLU, plan("comparison", models=["FooNet", "BarNet"]))
    assert len(calls) == 1  # no metric or dataset: a whole-table read would be unscoped


def test_a_row_two_tables_report_asks_for_each_value_with_its_table_not_a_dispute():
    r = row("Ours - det", "9.93 ± 1.67", metric="DP", dataset="GERMAN", setting="DP; GENDER", hib="no")
    r.values = ["9.93 ± 1.67", "2.89 ± 1.61"]
    r.value_tables = {"9.93 ± 1.67": "Table 4", "2.89 ± 1.61": "Table 5"}
    from results_core import flag_conflicts

    flag_conflicts([r])
    text = qr.row_text(r)
    assert text.endswith(f"— {qr.TABLES_NOTE}") and qr.CONFLICT_NOTE not in text
    assert "9.93 ± 1.67 [Table 4] | 2.89 ± 1.61 [Table 5]" in text
    tail = qr._conflict_tail([r])
    assert (
        "Conflicting" not in tail
        and "Values by table (Ours - det: 9.93 ± 1.67 [Table 4] | 2.89 ± 1.61 [Table 5])" in tail
    )


def test_slot_terms_drop_trailing_sentence_punctuation():
    # pacbayes: the plan wrote "Ours - det." and the lookup for the stored "Ours - det" found nothing
    assert qr.slot_terms(["Ours - det.", "Ours - det", "GERMAN;"], "models") == ["Ours - det", "GERMAN"]
    assert qr.slot_terms(["T5."], "models") == ["T5"]  # still a short model name


# ── 2026-12-10 retest fixes: table terms, leads, scales, table gaps ──────────
def test_table_terms_leave_the_slots_and_the_question_adds_its_tables():
    assert qr.table_label("table 4") == "Table 4" and qr.table_label("Tab. 2") == "Table 2"
    assert qr.table_label("Table 4 results") == "" and qr.table_label("5-shot") == ""
    assert qr.tables_in("Compare Table 2 (U-Net) and Table 3, and Tables 5 and 6.") == [
        "Table 2", "Table 3", "Table 5", "Table 6"]  # fmt: skip
    slots = qr._plan_slots(plan("comparison", models=["STAIR"], settings=["Table 4", "5-shot"]), "In Table 4, ...")
    assert slots["settings"] == ["5-shot"] and slots["tables"] == ["Table 4"] and slots["exclude"] == []


def _stair_records():
    out = []
    for domain, stair, dsi, bm25 in (("Law", "80.8", "73.3", "62.0"), ("Med", "86.1", "82.1", "59.6"),
                                     ("Education", "83.3", "76.2", "58.7")):  # fmt: skip
        ds = f"SearchTome ({domain})"
        out += [rec("STAIR", stair, metric="Recall@1", dataset=ds, setting="", table="Table 4"),
                rec("DSI", dsi, metric="Recall@1", dataset=ds, setting="", table="Table 4"),
                rec("BM25", bm25, metric="Recall@1", dataset=ds, setting="", table="Table 4")]  # fmt: skip
    return out


def test_a_named_table_is_read_whole_and_the_lead_over_the_runner_up_is_computed():
    # STAIR Table 4: "in which domain is STAIR's Recall@1 lead over the runner-up largest / smallest?"
    records = _stair_records()

    def answer(q, params):
        if params.get("tables"):
            return records
        return [r for r in records if r["model"] == "STAIR"]

    res, calls = route(None, plan("comparison", models=["STAIR"], metrics=["Recall@1"], settings=["Table 4"]),
                       rows_by_query=answer)  # fmt: skip
    assert any(p.get("tables") == ["table4"] for _, p in calls)
    assert all("settings" not in p for _, p in calls)  # "Table 4" is no setting: no relaxed read
    lead = res.facts[0]
    assert lead.kind == "lead"
    assert lead.text == (
        "Lead (computed) of STAIR over the best row not named in the question, Recall@1, higher is better: "
        "SearchTome (Education): 83.3 vs DSI 76.2, STAIR minus DSI = +7.1; "
        "SearchTome (Law): 80.8 vs DSI 73.3, STAIR minus DSI = +7.5; "
        "SearchTome (Med): 86.1 vs DSI 82.1, STAIR minus DSI = +4.0. "
        "Largest lead: SearchTome (Law) (+7.5); smallest: SearchTome (Med) (+4.0)."
    )
    assert lead.data["largest"] == "SearchTome (Law)" and lead.data["smallest"] == "SearchTome (Med)"
    assert qr.validate_computed_fact(lead)
    lead.data["differences"][0] = 9.9
    assert not qr.validate_computed_fact(lead)
    assert sum(f.kind == "comparison" for f in res.facts) == 3  # one ranking per domain of the table


def test_lead_leaves_out_other_named_rows_and_the_rows_the_question_excludes():
    # Attention Table 2: "the best single (non-ensemble) earlier model" on EN-FR is MoE, not ConvS2S Ensemble.
    group = [row("Transformer (big)", "41.8", metric="BLEU", dataset="EN-FR", setting=""),
             row("Transformer (base model)", "38.1", metric="BLEU", dataset="EN-FR", setting=""),
             row("ConvS2S Ensemble", "41.29", metric="BLEU", dataset="EN-FR", setting=""),
             row("MoE", "40.56", metric="BLEU", dataset="EN-FR", setting=""),
             row("ConvS2S", "40.46", metric="BLEU", dataset="EN-FR", setting="")]  # fmt: skip
    named = ["Transformer (big)", "Transformer (base model)"]
    plain = qr.lead_fact("Transformer (big)", named, [], [group])
    assert plain is not None and "vs ConvS2S Ensemble 41.29" in plain.text and plain.data["differences"] == [0.51]
    single = qr.lead_fact("Transformer (big)", named, ["Ensemble"], [group])
    assert single is not None
    assert single.text == (
        "Lead (computed) of Transformer (big) over the best row not named in the question, rows naming 'Ensemble' "
        "left out, BLEU, higher is better: EN-FR: 41.8 vs MoE 40.56, Transformer (big) minus MoE = +1.24."
    )
    base = qr.lead_fact("Transformer (base model)", named, ["Ensemble"], [group])
    assert base is not None and base.data["differences"] == [-2.46]  # behind: the sign says so


def test_lead_needs_a_known_direction_and_one_unit():
    unknown = [row("A", "1.0", hib="unknown"), row("B", "2.0", hib="unknown")]
    assert qr.lead_fact("A", ["A"], [], [unknown]) is None
    units = [row("A", "10 ms"), row("B", "2 s")]
    assert qr.lead_fact("A", ["A"], [], [units]) is None


def test_a_comparison_mixing_fractions_and_percentages_ranks_on_one_scale():
    # Salt review Table 8: IoU/mAP printed as 0.89646 by one study and 91.59 by another.
    rows = [row("Babakhin", "0.89646", metric="IoU/mAP", dataset="TGS", setting=""),
            row("Zhang U-net + PPM", "91.59", metric="IoU/mAP", dataset="TGS", setting=""),
            row("Li ResNeSt-269", "87.32", metric="IoU/mAP", dataset="TGS", setting="")]  # fmt: skip
    (fact,) = qr.comparison_facts(rows)
    assert fact.text == (
        "Ranking (computed) on IoU/mAP on TGS, on one 0-1 scale (values above 1 read as percentages), higher is "
        "better: Zhang U-net + PPM 91.59 > Babakhin 0.89646 > Li ResNeSt-269 87.32. Best: Zhang U-net + PPM."
    )
    assert fact.data["scale"] == "0-1" and [r.best for r in rows] == [False, True, False]
    assert qr.validate_computed_fact(fact)
    assert qr.common_scale([row("A", "12.5"), row("B", "88.0")]) is None  # one scale already
    assert qr.common_scale([row("A", "0.5"), row("B", "250")]) is None  # not a percentage


def test_a_row_two_tables_report_gets_the_difference_between_its_tables():
    # pacbayes: Table 4's bound 9.93 and Table 5's test value 2.89 for one classifier.
    r = row("Ours - det", "9.93 ± 1.67", metric="DP", dataset="GERMAN", setting="DP; GENDER", hib="no",
            values=["9.93 ± 1.67", "2.89 ± 1.61"], value_tables={"9.93 ± 1.67": "Table 4", "2.89 ± 1.61": "Table 5"},
            conflicts=["multiple_values: 9.93 ± 1.67 [Table 4] | 2.89 ± 1.61 [Table 5]"])  # fmt: skip
    fact = qr.table_gap_fact(r)
    assert fact is not None and fact.text == (
        "Difference between tables (computed) for Ours - det — DP on GERMAN (DP; GENDER): "
        "9.93 ± 1.67 [Table 4] minus 2.89 ± 1.61 [Table 5] = +7.04."
    )
    assert fact.data["absolute"] == 7.04 and qr.validate_computed_fact(fact)
    fact.data["absolute"] = 7.0
    assert not qr.validate_computed_fact(fact)
    assert qr.table_gap_fact(row("A", "1.0")) is None


def test_lookup_without_rows_for_a_dataset_reads_again_without_it():
    # ensemble Table 4 names no dataset: "U-Net + EfficientNetB7 on TGS" found nothing.
    stored = rec("U-Net + EfficientNetB7", "0.885", metric="IoU", dataset="", setting="")

    def answer(q, params):
        return [] if params.get("datasets") else [stored]

    res, calls = route(None, plan("lookup", models=["U-Net + EfficientNetB7"], metrics=["IoU"], datasets=["TGS"]),
                       rows_by_query=answer)  # fmt: skip
    assert (
        "datasets" in calls[0][1] and "datasets" not in calls[1][1] and calls[1][1]["models"] == ["unet+efficientnetb7"]
    )
    assert res.route == "lookup" and "'TGS'" in res.note and "setting and dataset" in res.note


def _ensemble_pool():
    def r(model, value, table, setting="", dataset="", captions=()):
        base = row(model, value, metric="IoU", dataset=dataset, setting=setting, captions=list(captions))
        return dataclasses.replace(base, table=table)

    return [
        r("EfficientNetB7", "0.883", "Table 2", "U-Net decoder", "TGS dataset", ["Table 2 ... using U-Net decoder"]),
        r("EfficientNetB7", "0.885", "Table 3", "", "TGS", ["Table 3 ... using Link-Net decoder"]),
        r("U-Net + EfficientNetB7 (Ours)", "0.885", "Table 4"),
        r("LinkNet + EfficientNetB7 (Ours)", "0.883", "Table 4"),
        r("U-Net + Xception", "0.875", "Table 4"),
        r("EfficientNetB7", "0.883", "Table 10", "U-Net", "TGS"),
        r("EfficientNetB7", "0.885", "Table 10", "LinkNet", "TGS"),
        r("U-Net with EfficientNetB7", "0.857", "Table 9", "Validation; Optimizer Adam"),  # another condition
        r("U-Net + EfficientNetB7", "0.942", "Table 5", "", "SEAM"),  # another dataset
    ]


def test_one_combination_printed_differently_by_several_tables_is_checked_and_a_swap_found():
    # Ensemble: Table 2 "EfficientNetB7" under its U-Net caption, Table 4 "U-Net + EfficientNetB7 (Ours)".
    pool = _ensemble_pool()
    assert qr.config_parts("U-Net + EfficientNetB7 (Ours)") == ["unet", "efficientnetb7"]
    assert qr.config_parts("EfficientNetB7") == []
    fact = qr.agreement_fact("U-Net + EfficientNetB7", ["TGS"], pool)
    assert fact is not None and fact.data["values"] == {"Table 2": "0.883", "Table 4": "0.885", "Table 10": "0.883"}
    assert fact.text == (
        "Cross-table check (computed) for U-Net + EfficientNetB7 — IoU: Table 2 0.883; Table 4 0.885; "
        "Table 10 0.883. The tables disagree. Table 4 gives U-Net + EfficientNetB7 0.885 and "
        "LinkNet + EfficientNetB7 (Ours) 0.883; Table 2, Table 10 give U-Net + EfficientNetB7 0.883 and "
        "Table 3, Table 10 give LinkNet + EfficientNetB7 (Ours) 0.885: the two values look swapped in Table 4."
    )
    assert qr.validate_computed_fact(fact)
    agree = [r for r in pool if r.table != "Table 4"]
    assert qr.agreement_fact("U-Net + EfficientNetB7", ["TGS"], agree) is None  # they agree without Table 4


def test_the_route_reads_the_odd_tables_rows_and_their_combinations_elsewhere():
    records = [
        {**rec(r.model, r.value, metric="IoU", dataset=r.dataset, setting=r.setting), "table": r.table,
         "captions": r.captions}
        for r in _ensemble_pool()
    ]  # fmt: skip

    def answer(q, params):
        if params.get("tables"):
            return [x for x in records if x["table"] in ("Table 4",)]
        terms = params.get("models", [])
        return [x for x in records if any(t in qr.normalise_term(x["model"]) for t in terms)]

    res, calls = route(None, plan("lookup", models=["U-Net + EfficientNetB7"], metrics=["IoU"], datasets=["TGS"]),
                       rows_by_query=answer)  # fmt: skip
    check = res.facts[0]
    assert check.kind == "agreement" and "look swapped in Table 4" in check.text
    assert any(p.get("tables") == ["table4"] for _, p in calls)


# ── rank changes between two tables ──────────────────────────────────────────
def _ranking(table, values, decoder):
    return [
        dataclasses.replace(row(m, v, metric="IoU", dataset="TGS", setting=decoder), table=table) for m, v in values
    ]


def test_rank_changes_between_two_tables_are_computed_over_the_shared_rows():
    # Ensemble Tables 2 and 3: the same encoders under two decoders, ranked by IoU.
    first = _ranking("Table 2", [("B7", "0.883"), ("B5", "0.880"), ("R50", "0.870"), ("V16", "0.860")], "U-Net")
    second = _ranking("Table 3", [("B7", "0.885"), ("B5", "0.861"), ("R50", "0.875"), ("Only2", "0.9")], "LinkNet")
    fact = qr.rank_change_fact(first, second)
    assert fact is not None and fact.kind == "rank_change"
    assert fact.data["places"] == [["B7", 1, 1], ["B5", 2, 3], ["R50", 3, 2]]
    assert fact.data["swaps"] == [["B5", "R50"]]
    assert "B5 2nd → 3rd, R50 3rd → 2nd. Every other row keeps its place: B7 1st." in fact.text
    assert "3 rows in both, higher is better" in fact.text
    assert qr.validate_computed_fact(fact)
    fact.data["swaps"] = []
    assert not qr.validate_computed_fact(fact)


def test_rank_changes_need_enough_shared_rows_one_metric_and_a_direction():
    a = _ranking("Table 2", [("B7", "0.883"), ("B5", "0.880"), ("R50", "0.870")], "U-Net")
    assert qr.rank_change_fact(a, _ranking("Table 3", [("B7", "0.9"), ("B5", "0.8")], "x")) is None
    other_metric = [dataclasses.replace(r, metric="Dice") for r in _ranking("Table 3", [("B7", "1"), ("B5", "2"),
                                                                                     ("R50", "3")], "x")]  # fmt: skip
    assert qr.rank_change_fact(a, other_metric) is None
    unknown = [dataclasses.replace(r, higher_is_better="unknown") for r in a]
    assert qr.rank_change_fact(unknown, [dataclasses.replace(r, table="Table 3") for r in unknown]) is None
    same = qr.rank_change_fact(a, [dataclasses.replace(r, table="Table 3") for r in a])
    assert same is not None and "every row keeps its place; no pair swaps" in same.text
    assert qr.rank_change_facts([a, a]) == []  # one table is no rank change


def test_ordinals():
    assert [qr._ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21, 22, 112)] == [
        "1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "112th"]  # fmt: skip


def test_a_lead_lists_every_row_ahead_of_the_named_one_and_where_it_is_not_best():
    # Freehand Table 2: "which harnesses are faster than Freehand, per setting?" (lower is better)
    tbs = [
        row(m, v, metric="Time", dataset="TBS", setting="GPT", hib="no")
        for m, v in (("Freehand", "50.1"), ("Codex", "35.3"), ("Pi", "47.4"), ("Claude Code", "60.0"))
    ]
    tb4 = [row(m, v, metric="Time", dataset="TB4", setting="GPT", hib="no")
           for m, v in (("Freehand", "20.0"), ("Codex", "25.0"), ("Pi", "30.0"))]  # fmt: skip
    fact = qr.lead_fact("Freehand", ["Freehand"], [], [tbs, tb4])
    assert fact is not None
    assert fact.data["leads"][0]["ahead"] == [["Codex", "35.3"], ["Pi", "47.4"]]
    assert fact.data["leads"][1]["ahead"] == []
    assert "rows ahead of Freehand: Codex 35.3, Pi 47.4" in fact.text
    assert fact.data["behind_in"] == ["TBS (GPT)"]
    assert "Freehand is not the best row in: TBS (GPT); it is the best in: TB4 (GPT)." in fact.text
    assert qr.validate_computed_fact(fact)


# ── value anchors ────────────────────────────────────────────────────────────
def test_quoted_values_are_decimals_that_are_not_part_of_a_name():
    q = "Which harness scored 53.7 on Terminal-Bench 4 (Section 4.1, Table 2.1), GPT-4.5 or v1.2?"
    assert qr.quoted_values(q) == [qr.Decimal("53.7")]
    assert qr.quoted_values("The run at 85.2 and 85.2% on RTE, then 0.25") == [qr.Decimal("85.2"), qr.Decimal("0.25")]
    assert qr.quoted_values("") == []


def test_anchor_rows_prefer_the_rows_a_planned_model_names():
    pool = [row("mini-swe-agent", "53.7", setting="GPT-6-astra"), row("Codex", "53.7", setting="Claude"),
            row("Pi", "47.4")]  # fmt: skip
    values = [qr.Decimal("53.7")]
    assert [r.model for r in qr.anchor_rows(pool, values, [])] == ["mini-swe-agent", "Codex"]
    assert [r.model for r in qr.anchor_rows(pool, values, ["GPT-6-astra"])] == ["mini-swe-agent"]
    assert qr.anchor_rows(pool, [qr.Decimal("1.5")], []) == []


def test_value_anchors_read_by_metric_and_dataset_then_one_of_them():
    rows = [rec("RoBERTa-large LoRA†", "85.2", metric="accuracy", dataset="RTE", setting="")]

    def answer(q, params):  # the plan's metric "Val. Acc." matches no stored metric
        return rows if not params.get("metrics") else []

    driver, _ = neo4j_mock(answer)
    slots = {"models": [], "metrics": ["Val. Acc."], "datasets": ["RTE"], "settings": [], "tables": []}
    hits = qr.value_anchors(driver, slots, "The run that scored 85.2 on RTE: what rank did it use?")
    assert [r.model for r in hits] == ["RoBERTa-large LoRA†"]
    assert qr.value_anchors(driver, slots, "What rank did RTE use?") == []
    named = {**slots, "datasets": ["OSWorld 2.1"]}  # the quoted value is part of a name
    assert qr.value_anchors(driver, named, "What did OSWorld 2.1 measure?") == []
    fact = qr.anchor_fact(hits[0])
    assert fact.kind == "row" and fact.text.startswith("Row holding the value the question quotes")


def test_anchored_parts_name_the_anchored_row_in_each_part():
    anchor = row("mini-swe-agent", "53.7", setting="GPT-6-astra")
    parts = ["Which harness scored 53.7?", "What timeout does Codex hardcode?", "Does mini-swe-agent retry?"]
    out = qr.anchored_parts(parts, [anchor], ["Codex"])
    assert out == ["Which harness scored 53.7? (mini-swe-agent (GPT-6-astra))",
                   "What timeout does mini-swe-agent hardcode?", "Does mini-swe-agent retry?"]  # fmt: skip
    assert qr.anchored_parts(parts, [], ["Codex"]) == parts


def test_a_planned_metric_the_table_does_not_print_reads_the_whole_table():
    # Freehand Table 2 prints "Time"; the plan asks for "runtime".
    records = [rec("Codex", "35.3", metric="Time", dataset="TBS", table="Table 2"),
               rec("Codex", "54.6", metric="Score", dataset="TBS", table="Table 2"),
               rec("Codex", "20.0", metric="Time", dataset="TB4", table="Table 2")]  # fmt: skip

    def answer(q, params):
        return [] if params.get("metrics") else records

    driver, _ = neo4j_mock(answer)
    groups = qr._table_groups(driver, ["Table 2"], ["runtime time"], ["TBS"])
    assert [(r.metric, r.dataset) for g in groups.values() for r in g] == [("Time", "TBS")]
    assert qr._table_groups(driver, [], ["x"]) == {}
