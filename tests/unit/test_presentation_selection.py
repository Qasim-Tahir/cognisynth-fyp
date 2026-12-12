"""Headline coverage, stable sampling and shared comparator regressions."""

from copy import deepcopy

from presentation_evidence import Result
from presentation_plan import build_plan
from presentation_validate import validate_plan
from tests.unit.test_presentation_plan import rich_bundle


def row(identifier, model, value, *, metric="cost", setting="", dataset="", table="Table 3"):
    return Result(
        id=identifier,
        table=table,
        caption="Reported measurements",
        locations=[],
        row={
            "model": model,
            "metric": metric,
            "value": value,
            "values": [value],
            "setting": setting,
            "dataset": dataset,
            "table": table,
            "group": "",
            "higher_is_better": "no",
            "conflicts": [],
        },
    )


def headline(plan, bundle):
    ids = next(s.result_row_ids for s in plan.slides if s.purpose == "headline_result")
    return [r for identifier in ids for r in bundle.results if r.id == identifier]


def test_headline_uses_primary_with_external_comparators_instead_of_identical_ablation_costs():
    bundle = rich_bundle()
    bundle.primary_model = "OurMethod"
    bundle.results = [
        row(str(i), model, value)
        for i, (model, value) in enumerate(
            [
                ("OurMethod", "0.001"),
                ("OurMethod (w/o A)", "0.001"),
                ("OurMethod (w/o B)", "0.001"),
                ("Baseline A", "0.003"),
                ("Baseline B", "1.667"),
            ]
        )
    ]
    plan = build_plan(bundle)
    selected = headline(plan, bundle)
    assert selected[0].row["model"] == "OurMethod"
    assert any(not r.row["model"].startswith("OurMethod") for r in selected)
    assert len({r.row["value"] for r in selected}) > 1
    assert plan.selection is not None
    assert plan.selection.selected_row_ids == [r.id for r in selected]
    assert plan.selection.rationale
    assert set(plan.selection.omitted_row_ids) == {r.id for r in bundle.results} - {r.id for r in selected}
    assert validate_plan(plan, bundle).valid


ENSEMBLE_TABLE = [
    ("Ensemble w/ Averaging", "0.888"),
    ("Ensemble w/ Weighted Averaging (proposed)", "0.889"),
    ("Ensemble w/ Majority Voting", "0.887"),
    ("U-Net + EfficientNetB7", "0.885"),
    ("U-Net + Xception", "0.875"),
]


def test_headline_anchors_on_the_row_the_authors_mark_as_proposed():
    # The primary name ("ensemble") matches every ensemble variant; the label marks which one is the paper's.
    bundle = rich_bundle()
    bundle.primary_model = "ensemble"
    bundle.results = [row(str(i), m, v, metric="IoU", table="Table 4") for i, (m, v) in enumerate(ENSEMBLE_TABLE)]
    selected = headline(build_plan(bundle), bundle)
    assert selected[0].row["model"] == "Ensemble w/ Weighted Averaging (proposed)"
    assert "U-Net + Xception" in {r.row["model"] for r in selected}


def test_a_proposed_row_anchors_the_headline_without_a_primary_name_and_is_never_a_comparator():
    bundle = rich_bundle()
    bundle.primary_model = ""
    bundle.results = [row(str(i), m, v, metric="IoU", table="Table 4") for i, (m, v) in enumerate(ENSEMBLE_TABLE)]
    selected = headline(build_plan(bundle), bundle)
    assert selected[0].row["model"] == "Ensemble w/ Weighted Averaging (proposed)"
    assert [r.row["model"] for r in selected].count("Ensemble w/ Weighted Averaging (proposed)") == 1


def test_headline_meaning_is_invariant_to_identifiers_and_input_order():
    bundle = rich_bundle()
    original = bundle.results[0]
    bundle.results = []
    for i, (model, value) in enumerate(
        [("Model", "97%"), ("Baseline B", "95%"), ("Baseline A", "96%"), ("Baseline C", "90%")]
    ):
        r = original.model_copy(deep=True)
        r.id, r.row["model"], r.row["value"] = str(i), model, value
        r.row["values"] = [value]
        r.warnings = []
        bundle.results.append(r)
    first = [(r.row["model"], r.row["value"]) for r in headline(build_plan(bundle), bundle)]
    changed = deepcopy(bundle)
    changed.results.reverse()
    for i, r in enumerate(changed.results):
        r.id = f"changed-{i}"
    second = [(r.row["model"], r.row["value"]) for r in headline(build_plan(changed), changed)]
    assert first == second


def test_configuration_sampling_covers_low_middle_high_conditions():
    bundle = rich_bundle()
    bundle.results = [
        row(
            str(i),
            "Model",
            f"{90 + i}%",
            metric="precision",
            dataset="Compression",
            setting=f"Vision Tokens=100; Text Tokens {start}-{start + 100}",
        )
        for i, start in enumerate(range(600, 1300, 100))
    ]
    selected = headline(build_plan(bundle), bundle)
    assert {r.row["setting"] for r in selected} == {
        "Vision Tokens=100; Text Tokens 600-700",
        "Vision Tokens=100; Text Tokens 900-1000",
        "Vision Tokens=100; Text Tokens 1200-1300",
    }


def test_table_and_chart_keep_the_same_gnmt_variant_and_exact_rows():
    bundle = rich_bundle()
    bundle.primary_model = "Transformer"
    bundle.results = [
        row(str(i), model, value, metric="BLEU", dataset="WMT 2014", setting="English-to-French", table="Table 2")
        for i, (model, value) in enumerate(
            [
                ("Transformer big", "41.8"),
                ("Transformer base", "38.1"),
                ("GNMT + RL Ensemble", "41.16"),
                ("GNMT + RL", "39.92"),
            ]
        )
    ]
    for r in bundle.results:
        r.row["higher_is_better"] = "yes"
    for profile in ("short", "standard"):
        plan = build_plan(bundle, profile)
        table = next(s for s in plan.slides if s.purpose == "headline_result")
        chart = next(s for s in plan.slides if s.purpose == "comparison")
        assert chart.result_row_ids == table.result_row_ids
        assert chart.layout == "results_chart"


def test_setup_selection_follows_the_headline_experiment_in_both_profiles():
    from presentation_evidence import build_evidence

    chunks = [
        {
            "id": "chunk_00001",
            "text": "For parsing, we train a four-layer model on the WSJ 23 corpus using 40K sentences.",
            "pages": [9],
            "section": "Constituency parsing",
        },
        {
            "id": "chunk_00002",
            "text": (
                "We train on WMT 2014 English-German using 4.5 million sentence pairs. "
                "For WMT 2014 English-to-French translation, we train with 36 million sentence pairs."
            ),
            "pages": [7],
            "section": "Translation experiments",
        },
    ]
    bundle = build_evidence(
        {"title": "Two-task study", "chunks": chunks, "relations": []},
        {
            "primary_model": "Transformer",
            "field_contexts": {
                "evaluation": {
                    "answer_with_citations": "Both tasks are evaluated [E1][E2].",
                    "evidence_ids": {"E1": chunks[0]["id"], "E2": chunks[1]["id"]},
                    "chunks": chunks,
                }
            },
        },
        "",
    )
    bundle.results = [
        row(
            "main",
            "Transformer big",
            "41.8",
            metric="BLEU",
            dataset="WMT 2014",
            setting="English-to-French",
            table="Table 2",
        ),
        row("other", "Other", "40.0", metric="BLEU", dataset="WMT 2014", setting="English-to-French", table="Table 2"),
    ]
    # The other condition is recorded, but its prose shares the selected source chunk.
    bundle.results.append(
        row(
            "german",
            "Transformer big",
            "28.4",
            metric="BLEU",
            dataset="WMT 2014",
            setting="English-to-German",
            table="Table 2",
        )
    )
    from presentation_evidence import Location

    for r in bundle.results:
        r.row["higher_is_better"] = "yes"
        r.locations = [Location(chunk_id="chunk_00002")]
    for profile in ("short", "standard"):
        plan = build_plan(bundle, profile)
        setup = [
            x
            for slide in plan.slides
            if slide.purpose in ("experimental_setup", "headline_result")
            for x in slide.statements
            if x.origin != "result"
        ]
        assert setup
        assert all("WSJ" not in x.text and "English-German" not in x.text for x in setup)
        assert any("36 million sentence pairs" in x.text for x in setup)


def test_selection_audit_cannot_disagree_with_headline_after_rehash():
    from presentation_plan import plan_identity

    bundle = rich_bundle()
    plan = build_plan(bundle)
    plan.selection.selected_row_ids = ["invented"]
    plan.content_id = plan_identity(plan)
    assert "selection_identity" in {e.code for e in validate_plan(plan, bundle).errors}
