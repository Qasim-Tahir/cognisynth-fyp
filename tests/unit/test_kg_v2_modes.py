"""
FYP-36: rows grouped under a model ("DeepSeek-OCR (end2end)": Tiny / Small / Base / Large / Gundam)
are modes of that model. They are resolved before the generic-name filter, keep their own values,
and leave ungrouped generic words as noise. Rows are DeepSeek-OCR's Table 3; extraction is scripted.
"""

from __future__ import annotations

import kg_v2
from tests.fixtures.mode_tables import BASELINES, MODES, TABLE3, build_graph, table_schema, table_view


def _without_budget(setting):
    """The setting minus its token-budget parts (FYP-37 covers those): these tests are about modes."""
    return "; ".join(p for p in setting.split("; ") if not p.startswith(("Tokens=", "Valid Tokens=")))


def _scored(rels, column="English / overall"):
    """{(source, setting without budget): value} for the SCORED_ON edges of one column."""
    return {
        (r["src"], _without_budget(r["setting"])): r["value"]
        for r in rels
        if r["type"] == "SCORED_ON" and r["setting"].split("; ")[0] == column
    }


def _cell(label, col):
    j = [" / ".join(p) for p in TABLE3["header_paths"]].index(col)
    return next(r[j] for r in TABLE3["rows"] if r[0] == label)


# ─────────────────────────────────────────────
# The grouped table
# ─────────────────────────────────────────────
def test_each_mode_keeps_its_scores_under_the_parent_model():
    _, rels, _ = build_graph()
    scored = _scored(rels)
    for mode in MODES:
        assert scored[("DeepSeek-OCR", f"English / overall; Mode={mode}")] == _cell(mode, "English / overall")
    assert len({v for (src, _), v in scored.items() if src == "DeepSeek-OCR"}) == len(MODES)  # no merged values
    other = _scored(rels, "Chinese / overall")
    assert other[("DeepSeek-OCR", "Chinese / overall; Mode=Tiny")] == "0.361"
    assert other[("DeepSeek-OCR", "Chinese / overall; Mode=Large")] == "0.208"
    assert _scored(rels, "English / formula")[("DeepSeek-OCR", "English / formula; Mode=Gundam")] == "0.269"


def test_mode_edges_keep_table_group_and_source_chunk_provenance():
    _, rels, _ = build_graph()
    modes = [r for r in rels if r["type"] == "SCORED_ON" and "Mode=" in r["setting"]]
    assert len(modes) == len(MODES) * 3  # three metric columns in the fixture
    for r in modes:
        assert r["src"] == "DeepSeek-OCR" and r["tgt"] == "edit distance" and r["dataset"] == "OmniDocBench"
        assert r["table"] == "Table 3" and r["group"] == "DeepSeek-OCR (end2end)"
        assert r["higher_is_better"] == "no" and r["pages"] == [9]
        assert r["source_chunks"] and r["source_chunks"][0].startswith("chunk_")
    # Gundam-M is on the second table chunk, Tiny on the first: each edge points at its own row's chunk
    chunk = {r["setting"].split("Mode=")[1]: r["source_chunks"] for r in modes}
    assert chunk["Tiny"] != chunk["Gundam-M †200dpi"]


def test_the_footnote_marker_stays_in_the_mode_label():
    _, rels, _ = build_graph()
    assert ("DeepSeek-OCR", "English / overall; Mode=Gundam-M †200dpi") in _scored(rels)


def test_baseline_rows_and_their_values_are_untouched():
    _, rels, _ = build_graph()
    scored = _scored(rels)
    for name in BASELINES:
        assert scored[(name, "English / overall")] == _cell(name, "English / overall")
    assert not any("Mode=" in s for (src, s) in scored if src in BASELINES)
    assert {r["group"] for r in rels if r["src"] in BASELINES and r["type"] == "SCORED_ON"} == {"End-to-end Models"}


def test_mode_labels_do_not_become_entities_but_their_parent_is_evaluated_on_the_dataset():
    ents, rels, rejected = build_graph()
    names = {e["name"] for e in ents.values()}
    assert names.isdisjoint({"Tiny", "Small", "Base", "Large", "Gundam", "Gundam-M †200dpi"})
    assert {"DeepSeek-OCR", "Nougat", "GPT4o", "OmniDocBench", "edit distance"} <= names
    assert any(r["type"] == "EVALUATED_ON" and r["src"] == "DeepSeek-OCR" and r["tgt"] == "OmniDocBench" for r in rels)
    assert rejected["rel_unresolved"] == 0 and rejected["noise"] == 0
    assert all("mode" not in r and "mode_parents" not in r for r in rels)  # bookkeeping never leaks


# ─────────────────────────────────────────────
# Generic words stay noise outside grounded context
# ─────────────────────────────────────────────
def test_ungrouped_generic_rows_remain_noise():
    view = table_view(groups={m: "" for m in MODES})
    ents, rels, rejected = build_graph(view)
    assert not any(r["src"] == "DeepSeek-OCR" and r["type"] == "SCORED_ON" for r in rels)
    assert {"Tiny", "Small", "Base", "Large"} <= set(rejected["_samples"]["noise"])
    assert "Tiny SCORED_ON edit distance" in rejected["_samples"]["rel_unresolved"]
    assert "Tiny" not in {e["name"] for e in ents.values()}


def test_a_group_that_names_no_known_model_does_not_make_modes():
    for group in ("End-to-end Models", "Pipeline Models", "Ours (end2end)", "FooNet (end2end)"):
        view = table_view(groups={m: group for m in MODES})
        ents, rels, rejected = build_graph(view)
        assert not any("Mode=" in r["setting"] for r in rels), group
        assert not any(r["src"] == "DeepSeek-OCR" and r["type"] == "SCORED_ON" for r in rels), group
        assert "Tiny" in rejected["_samples"]["noise"], group
        assert {"Tiny", "Small"}.isdisjoint({e["name"] for e in ents.values()}), group


def test_a_group_naming_a_model_the_paper_never_mentions_is_not_enough():
    view = table_view(groups={m: "DeepSeek-OCR (end2end)" for m in MODES})
    ents, rels, _ = build_graph(view, prose="The paper evaluates on OmniDocBench.", prose_entities=())
    assert not any("Mode=" in r["setting"] for r in rels)
    assert "DeepSeek-OCR" not in {e["name"] for e in ents.values() if e["type"] == "MODEL"}


def test_a_group_naming_a_dataset_is_not_a_parent_model():
    view = table_view(groups={m: "OmniDocBench" for m in MODES})
    _, rels, _ = build_graph(view)
    assert not any("Mode=" in r["setting"] for r in rels)


def test_a_row_that_names_its_group_model_stays_its_own_model():
    assert kg_v2.mode_parents("Nougat-2", "Nougat (baselines)") == []
    assert kg_v2.mode_parents("Gundam", "Nougat (baselines)") == ["Nougat", "baselines"]
    view = table_view(groups={"Gundam": "Nougat (baselines)", "Tiny": "Tiny (small)"})
    _, rels, _ = build_graph(view, prose="Nougat is a baseline on OmniDocBench.", prose_entities=("Nougat",))
    scored = _scored(rels)
    assert scored[("Nougat", "English / overall; Mode=Gundam")] == "0.127"
    assert scored[("Nougat", "English / overall")] == "0.452"  # its own row, unchanged
    assert ("Tiny", "English / overall") not in scored  # a group of its own name: no parent


def test_setting_tables_are_not_reinterpreted():
    # Table 4 style: rows are modes of ONE model by the schema, with the label column's header
    rels = kg_v2.table_relations(
        {**table_schema("setting"), "subject_model": "DeepSeek-OCR"},
        table_view(),
        [],
    )
    assert rels and all("mode" not in r and "mode_parents" not in r for r in rels)
    assert all(r["source"] == "DeepSeek-OCR" for r in rels)


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def test_group_parent_candidates():
    assert kg_v2.group_parent_candidates("DeepSeek-OCR (end2end)") == ["DeepSeek-OCR", "end2end"]
    assert kg_v2.group_parent_candidates("DeepSeek-OCR") == ["DeepSeek-OCR"]
    assert kg_v2.group_parent_candidates("DeepSeek-OCR variants:") == ["DeepSeek-OCR"]
    assert kg_v2.group_parent_candidates("Ours (DeepSeek-OCR)") == ["Ours", "DeepSeek-OCR"]
    assert kg_v2.group_parent_candidates("") == [] and kg_v2.group_parent_candidates("(x)") == []


def test_mode_parents_skip_rows_that_contain_the_parent_name():
    assert kg_v2.mode_parents("Tiny", "DeepSeek-OCR (end2end)") == ["DeepSeek-OCR", "end2end"]
    assert kg_v2.mode_parents("DeepSeek-OCR Tiny", "DeepSeek-OCR (end2end)") == []
    assert kg_v2.mode_parents("Tiny", "") == [] and kg_v2.mode_parents("", "DeepSeek-OCR") == []
