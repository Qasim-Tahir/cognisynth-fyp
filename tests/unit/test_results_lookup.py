"""
results_lookup with the fake driver: the Cypher it builds, that every user value is a parameter,
the normalisation and list filters, grouping and ranking of what comes back, conflict flags and
the one-line format.
"""

from __future__ import annotations

import pytest

import kg_v2
import results_core as rc
import results_lookup as rl
from results_settings import quantity_term
from tests.fixtures.fakes import cypher_calls, neo4j_mock


def rec(model, value, metric="accuracy", dataset="MMLU", setting="5-shot", hib="yes", **kw):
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
        "chunks": ["chunk_00040"],
        **kw,
    }


def run(records, **kw):
    driver, session = neo4j_mock(lambda q, p: records)
    rows = rl.results_lookup(driver, **kw)
    return rows, cypher_calls(session)


# ── query building ───────────────────────────────────────────────────────────
def test_no_filters_queries_scored_on_with_only_a_limit_parameter():
    _, calls = run([])
    ((query, params),) = calls
    assert params == {"limit": rl.DEFAULT_LIMIT}
    assert "MATCH (m:Entity)-[r:SCORED_ON]->(met:Entity)" in query
    assert "r.value IS NOT NULL" in query and "LIMIT $limit" in query
    assert "$models" not in query and "$metrics" not in query
    assert "any(" not in query  # nothing to filter on


def test_every_filter_is_a_parameter_over_a_normalised_contains():
    _, calls = run([], model="GPT-4o", metric="Top-1 Acc", dataset="MMLU", setting="dev set", limit=7)
    ((query, params),) = calls
    assert params == {
        "models": ["gpt4o"],
        "metrics": ["top1acc"],
        "datasets": ["mmlu"],
        "settings": ["devset"],
        "limit": 7,
    }
    for name in ("m.name", "met.name", "coalesce(r.dataset, '')", "coalesce(r.setting, '')"):
        assert f"replace(replace(replace(toLower({name}), ' ', ''), '-', ''), '_', '') CONTAINS q" in query
    assert query.count("CONTAINS q") == 6  # model and metric: name + alias; dataset; setting
    assert "coalesce(m.aliases, [])" in query and "coalesce(met.aliases, [])" in query
    for param in ("$models", "$metrics", "$datasets", "$settings"):
        assert param in query


@pytest.mark.parametrize(
    "nasty",
    ["x'; MATCH (n) DETACH DELETE n //", "a` RETURN 1 //", "GPT-4o\n} UNION MATCH (n) RETURN n", "{$x}"],
)
def test_user_strings_never_reach_the_query_text(nasty):
    _, calls = run([], model=nasty, metric=[nasty], dataset=nasty, setting=nasty)
    ((query, params),) = calls
    assert nasty not in query and nasty.lower() not in query and rl.normalise_term(nasty) not in query
    for key in ("models", "metrics", "datasets"):
        assert params[key] == [rl.normalise_term(nasty)]
    # a setting is a substring parameter, or (when it reads as a quantity) filtered in Python
    assert params.get("settings", []) == ([] if quantity_term(nasty) else [rl.normalise_term(nasty)])


def test_the_query_text_depends_only_on_which_filters_are_present():
    a = rl.build_query(model="one", dataset="two")[0]
    b = rl.build_query(model=["completely", "different"], dataset="strings; DROP")[0]
    assert a == b
    assert a != rl.build_query(model="one")[0]


def test_relationship_type_is_the_fixed_scored_on_literal():
    assert rl.REL_TYPE == "SCORED_ON" and rl.REL_TYPE in kg_v2.RELATION_TYPES
    assert "[r:SCORED_ON]" in rl.build_query()[0]


def test_limit_is_clamped_to_at_least_one_and_coerced():
    assert rl.build_query(limit=0)[1]["limit"] == 1
    assert rl.build_query(limit=-5)[1]["limit"] == 1
    assert rl.build_query(limit="12")[1]["limit"] == 12  # type: ignore[arg-type]


# ── normalisation and list filters ───────────────────────────────────────────
@pytest.mark.parametrize(
    ("text", "norm"),
    [
        ("GPT-4o", "gpt4o"),
        ("gpt4o", "gpt4o"),
        ("top-1 acc", "top1acc"),
        ("Top1 Acc", "top1acc"),
        ("  Fine_Tuned  ", "finetuned"),
        ("5-shot", "5shot"),
        ("", ""),
        ("--", ""),
    ],
)
def test_normalise_term(text, norm):
    assert rl.normalise_term(text) == norm


def test_spellings_of_one_name_meet():
    assert rl.normalise_term("GPT-4o") == rl.normalise_term("gpt4o")
    assert rl.normalise_term("top-1 acc") == rl.normalise_term("Top1 Acc")


def test_list_filters_become_deduplicated_alternatives_and_blanks_are_dropped():
    _, calls = run([], model=["GPT-4o", "gpt4o", "Llama 3", "", " - "], metric=[], dataset=None, setting="  ")
    ((_, params),) = calls
    assert params == {"models": ["gpt4o", "llama3"], "limit": rl.DEFAULT_LIMIT}


def test_a_tuple_is_a_list_of_alternatives():
    assert rl.build_query(model=("abc", "bcd"))[1]["models"] == ["abc", "bcd"]


# ── what comes back ──────────────────────────────────────────────────────────
def test_rows_are_result_rows_with_everything_chat_cites():
    rows, _ = run([rec("DeepSeek-V3", "88.5", pages=[12, 13], chunks=["chunk_00040", "chunk_00041"])])
    (r,) = rows
    assert isinstance(r, rc.ResultRow)
    assert (r.model, r.metric, r.dataset, r.setting) == ("DeepSeek-V3", "accuracy", "MMLU", "5-shot")
    assert (r.value, r.number, r.higher_is_better, r.direction) == ("88.5", 88.5, "yes", "higher")
    assert (r.table, r.pages, r.conflicts) == ("Table 3", [12, 13], [])
    assert r.source_chunks == ["chunk_00040", "chunk_00041"]
    assert (r.page, r.chunk, r.best) == (12, "chunk_00040", False)


def test_rows_are_grouped_by_comparison_and_ranked_best_first():
    records = [
        rec("B", "70.0", setting="5-shot"),
        rec("A", "85.1", setting="5-shot"),
        rec("C", "n/a", setting="5-shot"),
        rec("D", "9.5", metric="perplexity", dataset="Wiki", setting="", hib="no"),
        rec("E", "7.5", metric="perplexity", dataset="Wiki", setting="", hib="no"),
        rec("F", "2.0 · 10^3", metric="FLOPs", dataset="", setting="", hib="no"),
        rec("G", "9.0 · 10^2", metric="FLOPs", dataset="", setting="", hib="no"),
        rec("Z", "1", setting="0-shot"),
    ]
    rows, _ = run(records)
    assert [(r.metric, r.setting, r.model) for r in rows] == [
        ("accuracy", "0-shot", "Z"),
        ("accuracy", "5-shot", "A"),
        ("accuracy", "5-shot", "B"),
        ("accuracy", "5-shot", "C"),
        ("FLOPs", "", "G"),  # lower is better, and 9.0 · 10^2 < 2.0 · 10^3
        ("FLOPs", "", "F"),
        ("perplexity", "", "E"),
        ("perplexity", "", "D"),
    ]


def test_a_group_takes_the_first_known_direction_of_its_members():
    rows, _ = run([rec("A", "1", hib="unknown"), rec("B", "3", hib="yes"), rec("C", "2", hib="unknown")])
    assert [r.model for r in rows] == ["B", "C", "A"]


def test_group_order_is_independent_of_the_order_neo4j_returns():
    records = [rec("A", "1", metric="b"), rec("B", "2", metric="A"), rec("C", "3", metric="c")]
    forward, _ = run(records)
    backward, _ = run(list(reversed(records)))
    assert [r.metric for r in forward] == [r.metric for r in backward] == ["A", "b", "c"]


def test_it_ranks_like_the_shared_core():
    records = [rec(m, v) for m, v in (("A", "1.5"), ("B", "10"), ("C", "n/a"), ("D", "10"))]
    rows, _ = run(records)
    expected = rc.rank_rows([rc.row_from_edge(r) for r in records])
    assert [r.model for r in rows] == [r.model for r in expected] == ["B", "D", "A", "C"]


def test_conflicts_are_flagged_and_no_row_is_dropped():
    records = [
        rec("A", "28.4", values=["28.4", "27.9"]),
        rec("A", "28.4", table="Table 4"),
        rec("B", "20.0"),
    ]
    rows, _ = run(records)
    assert len(rows) == 3
    (b,) = [r for r in rows if r.model == "B"]
    assert b.conflicts == []
    for a in (r for r in rows if r.model == "A"):
        assert any(c.startswith("multiple_tables: Table 3 (28.4 / 27.9) | Table 4 (28.4)") for c in a.conflicts)
    assert any(c == "multiple_values: 28.4 | 27.9" for r in rows for c in r.conflicts)


def test_best_is_left_for_the_caller():
    rows, _ = run([rec("A", "1"), rec("B", "2")])
    assert not any(r.best for r in rows)
    assert [r.model for r in rc.mark_best(rows)] == ["B"]


def test_null_properties_degrade_to_empty_values():
    rows, _ = run([{"model": "A", "metric": "m", "value": "5", "dataset": None, "setting": None, "hib": None}])
    (r,) = rows
    assert (r.dataset, r.setting, r.higher_is_better) == ("", "", "unknown")
    assert (r.pages, r.source_chunks, r.table, r.direction) == ([], [], "", None)


def test_a_full_page_of_edges_logs_a_warning(caplog):
    with caplog.at_level("WARNING", logger="results_lookup"):
        run([rec("A", "1"), rec("B", "2")], limit=2)
        assert "hit its limit of 2" in caplog.text
        caplog.clear()
        run([rec("A", "1")], limit=2)
        assert caplog.text == ""


def test_the_row_carries_pages_and_chunks_without_changing_the_export_json():
    import json

    import results_table as rt

    row = rc.row_from_edge(rec("A", "1"))
    table = rt.ResultTable(name="Table 3", rows=[row])
    out = json.loads(rt.to_json([table]))
    assert set(out["tables"][0]["rows"][0]) == {
        "model",
        "metric",
        "dataset",
        "setting",
        "value",
        "higher_is_better",
        "group",
        "page",
        "chunk",
        "best",
    }


# ── one citable line ─────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    ("kwargs", "line"),
    [
        (
            dict(model="DeepSeek-V3", metric="MMLU", setting="5-shot", value="88.5", table="Table 3", pages=[12]),
            "DeepSeek-V3 — MMLU (5-shot): 88.5 (higher is better; Table 3, p.12)",
        ),
        (
            dict(model="A", metric="accuracy", dataset="MMLU", value="1", higher_is_better="no", pages=[3, 4]),
            "A — accuracy on MMLU: 1 (lower is better; pp.3, 4)",
        ),
        (dict(model="A", metric="m", value="2", higher_is_better="unknown"), "A — m: 2"),
        (
            dict(model="A", metric="m", value="2", table="Table 1", conflicts=["multiple_values: 2 | 3"]),
            "A — m: 2 (higher is better; Table 1; conflict: multiple_values: 2 | 3)",
        ),
        # the column's unit follows the value (Paper2Video Table 3 prints minutes in the header) ...
        (
            dict(model="PaperTalker", metric="time", value="48.1", unit="min.", table="Table 3", higher_is_better="no"),
            "PaperTalker — time: 48.1 min. (lower is better; Table 3)",
        ),
        # ... unless the value already prints it
        (dict(model="A", metric="Arena", value="17.0%", unit="%"), "A — Arena: 17.0% (higher is better)"),
        # a caption names the table, so two tables with the same headers stay told apart
        (
            dict(
                model="Ours - det",
                metric="DP",
                value="9.93",
                table="Table 4",
                captions=["Table 4: Average bound values over 5 runs."],
                pages=[22],
            ),
            "Ours - det — DP: 9.93 (higher is better; Table 4: Average bound values over 5 runs., p.22)",
        ),
    ],
)
def test_format_result_row(kwargs, line):
    row = rc.ResultRow(**{"dataset": "", "setting": "", "higher_is_better": "yes", **kwargs})
    assert rl.format_result_row(row) == line
    assert rl.format_result_row(row) == line  # deterministic


def test_format_puts_each_value_beside_its_table_when_two_tables_report_the_row():
    row = rc.ResultRow("Ours - det", "DP", "GERMAN", "DP; GENDER", "9.93 ± 1.67", "no", table="Table 4", pages=[22, 23])
    row.values = ["9.93 ± 1.67", "2.89 ± 1.61"]
    row.value_tables = {"9.93 ± 1.67": "Table 4", "2.89 ± 1.61": "Table 5"}
    row.captions = ["Table 4: Average bound value", "Table 5: Average test value"]
    rc.flag_conflicts([row])
    assert rl.format_result_row(row) == (
        "Ours - det — DP on GERMAN (DP; GENDER): 9.93 ± 1.67 [Table 4: Average bound value] | "
        "2.89 ± 1.61 [Table 5: Average test value] (lower is better; pp.22, 23)"
    )


def test_format_falls_back_to_the_first_page_when_only_page_is_set():
    row = rc.ResultRow("A", "m", "", "", "1", "yes", page=9)
    assert rl.format_result_row(row) == "A — m: 1 (higher is better; p.9)"


def test_a_lookup_row_formats_end_to_end():
    rows, _ = run([rec("DeepSeek-V3", "88.5", metric="MMLU", dataset="")])
    assert rl.format_result_row(rows[0]) == "DeepSeek-V3 — MMLU (5-shot): 88.5 (higher is better; Table 3, p.12)"


# ── settings by number and unit (FYP-23) ─────────────────────────────────────
# DeepSeek-OCR's stored settings (outputs/v2_round4_deepseek): Table 2 and two sentences.
def fox(setting, value, metric="Precision"):
    return rec("DeepSeek-OCR", value, metric=metric, dataset="Fox", setting=setting, table="Table 2")


DEEPSEEK = [
    fox("Vision Tokens=64; Text Tokens 600-700", "96.5%"),
    fox("Vision Tokens=100; Text Tokens 600-700", "98.5%"),
    fox("Vision Tokens=64; Text Tokens 1200-1300", "59.1%"),
    fox("Vision Tokens=100; Text Tokens 1200-1300", "87.1%"),
    rec("DeepSeek-OCR", "98.5%", metric="Precision", dataset="", setting="100 vision tokens", hib="unknown"),
    rec("DeepSeek-OCR", "19.7x", metric="Compression", dataset="", setting="64 vision tokens", hib="unknown"),
    rec("Gundam", "0.127", metric="edit distance", dataset="OmniDocBench", setting="English / overall", hib="no"),
]


def settings_of(rows):
    return sorted({r.setting for r in rows})


def test_a_quantity_setting_reads_broadly_and_keeps_every_other_filter_as_a_parameter():
    _, calls = run([], model="DeepSeek-OCR", metric="precision", dataset="Fox", setting="under 100 tokens", limit=50)
    ((query, params),) = calls
    assert params == {"models": ["deepseekocr"], "metrics": ["precision"], "datasets": ["fox"], "limit": 50}
    assert "$settings" not in query and "under" not in query and "100" not in query
    assert rl.HAS_DIGIT in query  # fixed text: only edges whose setting has a number
    assert "LIMIT $limit" in query


def test_mixed_setting_terms_keep_the_substring_terms_as_a_parameter():
    _, calls = run([], setting=["<100 tokens", "English / overall"])
    ((query, params),) = calls
    assert params == {"settings": ["english/overall"], "limit": rl.DEFAULT_LIMIT}
    assert f"({rl.HAS_DIGIT} OR any(q IN $settings WHERE" in query


def test_the_query_text_depends_only_on_the_kinds_of_setting_term():
    assert rl.build_query(setting="<100 tokens")[0] == rl.build_query(setting="at least 7 layers")[0]
    assert rl.build_query(setting="<100 tokens")[0] != rl.build_query(setting="dev")[0]


@pytest.mark.parametrize(
    ("term", "expected"),
    [
        (
            "under 100 tokens",  # upper bounds are inclusive: the 100-token rows stay
            ["100 vision tokens", "64 vision tokens", "Vision Tokens=100; Text Tokens 1200-1300",
             "Vision Tokens=100; Text Tokens 600-700", "Vision Tokens=64; Text Tokens 1200-1300",
             "Vision Tokens=64; Text Tokens 600-700"],
        ),
        (
            "strictly under 100 tokens",
            ["64 vision tokens", "Vision Tokens=64; Text Tokens 1200-1300", "Vision Tokens=64; Text Tokens 600-700"],
        ),
        ("<64 tokens", ["64 vision tokens", "Vision Tokens=64; Text Tokens 1200-1300", "Vision Tokens=64; Text Tokens 600-700"]),
        ("under 63 tokens", []),
        (
            "more than 64 tokens",  # strict: the 64-token rows go, and text tokens do not count
            ["100 vision tokens", "Vision Tokens=100; Text Tokens 1200-1300", "Vision Tokens=100; Text Tokens 600-700"],
        ),
        (
            "at least 64 vision tokens",
            ["100 vision tokens", "64 vision tokens", "Vision Tokens=100; Text Tokens 1200-1300",
             "Vision Tokens=100; Text Tokens 600-700", "Vision Tokens=64; Text Tokens 1200-1300",
             "Vision Tokens=64; Text Tokens 600-700"],
        ),
        ("at least 1000 text tokens", ["Vision Tokens=100; Text Tokens 1200-1300", "Vision Tokens=64; Text Tokens 1200-1300"]),
        ("Vision Tokens=100", ["100 vision tokens", "Vision Tokens=100; Text Tokens 1200-1300", "Vision Tokens=100; Text Tokens 600-700"]),
    ],
)  # fmt: skip
def test_quantity_settings_filter_the_rows_by_number(term, expected):
    rows, _ = run(DEEPSEEK, setting=term)
    assert settings_of(rows) == expected


def test_quantity_and_substring_terms_are_alternatives():
    rows, _ = run(DEEPSEEK, setting=["strictly under 100 tokens", "english / overall"])
    assert settings_of(rows) == [
        "64 vision tokens",
        "English / overall",
        "Vision Tokens=64; Text Tokens 1200-1300",
        "Vision Tokens=64; Text Tokens 600-700",
    ]


def test_quantity_rows_stay_grouped_and_ranked():
    precision = [r for r in reversed(DEEPSEEK) if r["metric"] == "Precision"]  # what the metric filter returns
    rows, _ = run(precision, metric="precision", setting="<100 tokens")
    assert [(r.dataset, r.setting) for r in rows] == [
        ("", "100 vision tokens"),
        ("Fox", "Vision Tokens=100; Text Tokens 1200-1300"),
        ("Fox", "Vision Tokens=100; Text Tokens 600-700"),
        ("Fox", "Vision Tokens=64; Text Tokens 1200-1300"),
        ("Fox", "Vision Tokens=64; Text Tokens 600-700"),
    ]
    assert all(r.conflicts == [] for r in rows)


def test_the_broad_read_logs_what_it_kept_and_when_it_hit_the_limit(caplog):
    with caplog.at_level("INFO", logger="results_lookup"):
        rows, _ = run(DEEPSEEK, setting="under 100 tokens", limit=len(DEEPSEEK))
    assert len(rows) == 6
    assert "hit its limit of 7" in caplog.text
    assert "settings with <= 100 tokens kept 6 of 7 edges" in caplog.text


# ── short model and metric names (FYP-23) ────────────────────────────────────
def test_short_names_match_exactly_against_name_and_aliases():
    _, calls = run([], model=["T5", "Llama 3"], metric="F1")
    ((query, params),) = calls
    assert params == {"models": ["llama3"], "models_exact": ["t5"], "metrics_exact": ["f1"], "limit": rl.DEFAULT_LIMIT}
    norm = "replace(replace(replace(toLower({}), ' ', ''), '-', ''), '_', '')"
    assert f"{norm.format('m.name')} IN $models_exact" in query
    assert f"any(a IN coalesce(m.aliases, []) WHERE {norm.format('a')} IN $models_exact)" in query
    assert f"{norm.format('met.name')} IN $metrics_exact" in query
    assert "IN $metrics " not in query and "$metrics WHERE" not in query  # no substring metric test


@pytest.mark.parametrize("nasty", ["'", "`)", "}"])
def test_short_user_strings_are_parameters_too(nasty):
    query, params = rl.build_query(model=nasty, metric=nasty)
    assert params["models_exact"] == params["metrics_exact"] == [nasty]
    assert query == rl.build_query(model="T5", metric="F1")[0]


def test_result_vocabulary_lists_names_by_row_count_and_caps_each_slot():
    records = [
        {"model": "Ours - det", "metric": "DP", "dataset": "GERMAN", "n": 2},
        {"model": "Ours - sto", "metric": "DP", "dataset": "GERMAN", "n": 5},
        {"model": "O1 - sto", "metric": "EO", "dataset": "", "n": 1},
        {"model": "Ours - det", "metric": "EO", "dataset": "ADULT", "n": 4},
    ]
    driver, session = neo4j_mock(lambda q, p: records)
    assert rl.result_vocabulary(driver) == {
        "models": ["Ours - det", "Ours - sto", "O1 - sto"],  # 6, 5, 1 rows
        "metrics": ["DP", "EO"],
        "datasets": ["GERMAN", "ADULT"],  # a blank dataset is no name
    }
    assert rl.result_vocabulary(driver, per_slot=1) == {
        "models": ["Ours - det"],
        "metrics": ["DP"],
        "datasets": ["GERMAN"],
    }
    ((query, params),) = cypher_calls(session)[:1]
    assert "SCORED_ON" in query and params == {}  # no user value reaches the query


def test_result_vocabulary_of_a_graph_without_results_is_empty():
    assert rl.result_vocabulary(neo4j_mock()[0]) == {}


def test_a_base_name_next_to_its_variant_matches_exactly():
    _, params = rl.build_query(model=["PaperTalker", "PaperTalker (w/o Par.)"], variants_exact=True)
    assert params["models"] == ["papertalker(w/opar.)"]
    assert params["models_exact"] == ["papertalker"]
    _, alone = rl.build_query(model="PaperTalker", variants_exact=True)
    assert alone["models"] == ["papertalker"] and "models_exact" not in alone
    _, broad = rl.build_query(model=["PaperTalker", "PaperTalker (w/o Par.)"])  # the default, as ablations use
    assert broad["models"] == ["papertalker", "papertalker(w/opar.)"] and "models_exact" not in broad


def test_variant_words_and_unasked_variants():
    known = ["PaperTalker", "PaperTalker (w/o Par.)", "PaperTalker (w/o Talker)", "Ours", "Ours - det", "GPT-4 (5-shot)",
             "GPT-4"]  # fmt: skip
    assert rl.variant_words("PaperTalker (w/o Par.)", known) == ["par"]
    assert rl.variant_words("Ours - det", known) == ["det"]
    assert rl.variant_words("GPT-4 (5-shot)", known) == ["shot"]
    assert rl.variant_words("PaperTalker", known) == []  # a base name, not a variant
    assert rl.variant_words("FooNet (w/o)", ["FooNet"]) == []  # adds only how-words: nothing to judge by
    names = ["PaperTalker", "PaperTalker (w/o Par.)"]
    assert rl.unasked_variants(names, known, "How much does the cursor improve accuracy?") == ["PaperTalker (w/o Par.)"]
    assert rl.unasked_variants(names, known, "How much faster is parallel generation?") == []
    assert rl.unasked_variants(["Ours - det"], known, "the authors' deterministic classifier") == []
    assert rl.unasked_variants(["Unlisted (w/o X)"], known, "anything") == []  # extends no known name
    # Only ablated variants: others are often meant by a description or a number words cannot check
    known += ["Transformer", "Transformer (big)", "RAG", "RAG-Sequence"]
    q = "How long was the model that set the 28.4 BLEU record trained?"
    assert rl.unasked_variants(["Transformer (big)", "RAG-Sequence", "GPT-4 (5-shot)"], known, q) == []
    assert rl.unasked_variants(["FooNet without MoE"], ["FooNet"], "How fast is FooNet?") == ["FooNet without MoE"]


def test_a_table_filter_matches_the_source_table_or_a_value_table_exactly():
    query, params = rl.build_query(table=["Table 4", "table 4"], metric="Recall@1")
    assert params["tables"] == ["table4"]
    assert "IN $tables" in query and "r.value_tables" in query and "CONTAINS" in query  # metric still a substring
    assert "tables" not in rl.build_query(metric="Recall@1")[1]
