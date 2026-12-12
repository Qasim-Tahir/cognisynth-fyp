from copy import deepcopy
from io import BytesIO
from xml.etree import ElementTree
from zipfile import ZipFile

import pytest
from pptx import Presentation

from presentation_numeric import chart_verdict
from presentation_plan import build_plan, plan_identity, save_plan
from presentation_render import render_plan
from presentation_validate import validate_plan
from tests.unit.test_presentation_plan import rich_bundle


def clean_bundle():
    bundle = rich_bundle()
    bundle.results = [r for r in bundle.results if r.table == "Table 1"]
    for r in bundle.results:
        r.warnings = []
        r.row["conflicts"] = []
        r.row["value"] = "28.400%" if r.row["model"] == "Model" else "29.000%"
        r.row["higher_is_better"] = "no"
        r.row["values"] = [r.row["value"]]
    return bundle


def test_editable_chart_reopens_with_exact_workbook_values_and_printed_labels(tmp_path):
    bundle = clean_bundle()
    plan = build_plan(bundle, include_appendix=True)
    chart_plan = next(s for s in plan.slides if s.layout == "results_chart")
    path = tmp_path / "plan.json"
    save_plan(path, plan, bundle)
    deck, report = render_plan(path)
    output = tmp_path / "deck.pptx"
    deck.prs.save(output)
    charts = [shape.chart for slide in Presentation(output).slides for shape in slide.shapes if shape.has_chart]
    assert len(charts) == 1
    assert charts[0].value_axis.minimum_scale == 0
    assert list(charts[0].series[0].values) == [float(r.row["value"][:-1]) for r in bundle.results]
    assert [p.data_label.text_frame.text for p in charts[0].series[0].points] == [
        r.row["value"] for r in bundle.results
    ]
    with ZipFile(BytesIO(charts[0].part.chart_workbook.xlsx_part.blob)) as workbook:
        sheet = ElementTree.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
    ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    assert [float(sheet.find(f".//x:c[@r='B{i}']/x:v", ns).text) for i in (2, 3)] == list(charts[0].series[0].values)
    assert report.rendered_appendix_rows == 2
    assert "Lower is better" in "\n".join(
        shape.text for slide in deck.prs.slides for shape in slide.shapes if shape.has_text_frame
    )
    assert chart_plan.result_row_ids
    with ZipFile(output) as z:
        assert any(name.startswith("ppt/charts/chart") for name in z.namelist())


@pytest.mark.parametrize(
    "key,value",
    [
        ("value", "29 ms"),
        ("setting", "few-shot"),
        ("dataset", "Other"),
        ("value", "29 ± 1%"),
        ("model", "Model"),
        ("higher_is_better", "yes"),
        ("conflicts", ["contradiction"]),
    ],
)
def test_unsafe_chart_rows_are_excluded_and_edited_chart_rejected(key, value):
    bundle = clean_bundle()
    plan = build_plan(bundle)
    bundle.results[1].row[key] = value
    assert not chart_verdict(bundle.results)[0]
    # A caller cannot force a chart through a rehashed edited plan.
    from presentation_plan import evidence_identity

    plan.evidence_sha256 = evidence_identity(bundle)
    plan.content_id = plan_identity(plan)
    assert any(e.code == "numeric_chart" for e in validate_plan(plan, bundle).errors)
    assert not any(s.layout == "results_chart" for s in build_plan(bundle).slides)


def test_duplicate_and_contradictory_printed_values_are_not_resolved():
    bundle = clean_bundle()
    bundle.results[0].row["values"] = ["28.4%", "28.5%"]
    assert not chart_verdict(bundle.results)[0]
    bundle = clean_bundle()
    bundle.results.append(deepcopy(bundle.results[0]))
    assert not chart_verdict(bundle.results)[0]


def test_source_context_flags_relative_values_and_collapsed_qualifiers_without_repair():
    from presentation_numeric import source_warnings

    row = {"model": "PaperTalk GPT4.1", "value": "0.835", "setting": ""}
    text = "Columns: Method | Detail | Detail\nPaperTalk GPT4.1 ∗ — Detail: 0.835\nPaperTalk GPT4.1 — Detail: 0.842"
    assert set(source_warnings(row, [text])) == {"source_model_qualifiers_collapsed", "source_table_headers_ambiguous"}
    row = {"model": "PaperTalker", "value": "10%", "setting": ""}
    assert source_warnings(row, ["outperforms human-made presentations by 10% in PresentQuiz accuracy"]) == [
        "relative_value_requires_comparison_context"
    ]
    assert row["value"] == "10%"  # Flagging does not mutate archived extraction.
    assert source_warnings({"value": "10%", "setting": ""}, ["Absolute accuracy is 10%."]) == []


def test_primary_row_is_not_cut_out_of_a_comparison():
    bundle = clean_bundle()
    main = next(r for r in bundle.results if r.row["model"] == "Model")
    main.id = "zzz-primary-last-id"
    for i in range(4):
        other = deepcopy(bundle.results[1])
        other.id = f"aaa-{i}"
        other.row["model"] = f"Baseline {i}"
        bundle.results.append(other)
    plan = build_plan(bundle, "short")
    comparison = next(s for s in plan.slides if s.purpose == "comparison")
    assert main.id in comparison.result_row_ids and len(comparison.result_row_ids) <= 3


def test_chart_whose_conditions_line_would_not_fit_is_planned_as_a_table(tmp_path):
    # Short metric/dataset/setting, but group and table name push the line under the chart past one line:
    # the planner must choose a table instead of a chart the renderer refuses.
    bundle = clean_bundle()
    for r in bundle.results:
        r.row["group"] = "runtime (63 tasks, 5 rounds), normalized net agent runtime"
    ok, reasons = chart_verdict(bundle.results)
    assert not ok and "experimental_labels_require_table" in reasons
    plan = build_plan(bundle, include_appendix=True)
    assert not any(s.layout == "results_chart" for s in plan.slides)
    path = tmp_path / "plan.json"
    save_plan(path, plan, bundle)
    _deck, report = render_plan(path)
    assert report.rendered_appendix_rows == 2
