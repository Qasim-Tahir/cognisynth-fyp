"""Verified measurement headers and source-conflict disclosure."""

import pytest

from presentation_evidence import Location, Source
from presentation_plan import build_plan
from tests.unit.test_presentation_plan import rich_bundle
from tests.unit.test_presentation_selection import row


@pytest.mark.parametrize(
    "metric,header,unit", [("cost", "Cost ($)", "$"), ("time", "Time (min.)", "min."), ("tokens", "Token (K)", "K")]
)
def test_units_come_from_the_bound_header_without_changing_printed_value(metric, header, unit):
    b = rich_bundle()
    r = row("unit", "Model", "0.001", metric=metric)
    r.locations = [Location(chunk_id="table", table="Table 3", pages=[8])]
    b.results = [r]
    b.sources.append(
        Source(
            id="unit-source",
            field="results",
            local_id="E90",
            kind="chunk",
            resolved=True,
            text=f"Columns: Method | {header}\nModel — {header}: 0.001",
            locations=r.locations,
        )
    )
    before = b.model_dump_json()
    p = build_plan(b)
    assert p.result_context["unit"].unit == unit
    assert p.result_context["unit"].source_ids == ["unit-source"]
    assert b.model_dump_json() == before
    assert "0.001" in next(s for s in p.slides if s.purpose == "headline_result").takeaway


def test_unknown_cost_unit_is_flagged_without_guessing_dollars():
    b = rich_bundle()
    b.results = [row("unknown", "Model", "0.001")]
    context = build_plan(b).result_context["unknown"]
    assert context.unit is None
    assert "unit_not_recorded" in context.warnings


def test_same_model_task_metric_conflict_keeps_both_source_values():
    b = rich_bundle()
    b.primary_model = "Transformer"
    table = row(
        "table",
        "Transformer big",
        "41.8",
        metric="BLEU",
        dataset="WMT 2014",
        setting="English-to-French",
        table="Table 2",
    )
    prose = row(
        "prose",
        "Transformer big",
        "41.0",
        metric="BLEU",
        dataset="WMT 2014 English-to-French translation task",
        table="Reported in the text",
    )
    b.results = [table, prose]
    p = build_plan(b)
    assert p.result_context["table"].conflicts[0].other_row_id == "prose"
    assert p.result_context["table"].conflicts[0].other_value == "41.0"
    assert p.result_context["table"].conflicts[0].selected_value == "41.8"


@pytest.mark.parametrize("change", ["model", "setting", "approximate", "units"])
def test_distinct_variants_conditions_and_approximations_do_not_become_false_conflicts(change):
    b = rich_bundle()
    a = row("a", "Model big", "41.8", metric="BLEU", dataset="Benchmark", setting="zero-shot", table="Table 2")
    z = row(
        "z", "Model big", "41.0", metric="BLEU", dataset="Benchmark", setting="zero-shot", table="Reported in the text"
    )
    if change == "model":
        z.row["model"] = "Model base"
    if change == "setting":
        z.row["setting"] = "few-shot"
    if change == "approximate":
        z.row["value"] = "about 41"
    if change == "units":
        a.row["value"] = "41.8%"
    b.results = [a, z]
    assert not build_plan(b).result_context["a"].conflicts


def test_native_export_shows_units_and_keeps_setup_and_numeric_identity_in_notes(tmp_path):
    from pptx import Presentation

    from presentation_plan import save_plan
    from presentation_render import render_plan

    b = rich_bundle()
    b.primary_model = "PaperTalker"
    r = row("unit", "PaperTalker", "0.001", metric="cost")
    r.locations = [Location(chunk_id="table", table="Table 3", pages=[8])]
    b.results = [r]
    b.sources.append(
        Source(
            id="unit-source",
            field="results",
            local_id="E90",
            kind="chunk",
            resolved=True,
            text="Columns: Method | Cost ($)\nPaperTalker — Cost ($): 0.001",
            locations=r.locations,
        )
    )
    p = build_plan(b)
    path = tmp_path / "plan.json"
    save_plan(path, p, b)
    deck, _ = render_plan(path)
    deck.prs.save(tmp_path / "deck.pptx")
    exported = Presentation(tmp_path / "deck.pptx")
    visible = " ".join(shape.text for slide in exported.slides for shape in slide.shapes if shape.has_text_frame)
    notes = " ".join(s.notes_slide.notes_text_frame.text for s in exported.slides)
    assert "cost ($)" in visible
    assert "PaperTalker" in notes and "cost ($)" in notes and "0.001" in notes and "Table 3" in notes


def test_conflict_is_visible_and_in_notes_without_changing_table_value(tmp_path):
    from presentation_plan import save_plan
    from presentation_render import render_plan

    b = rich_bundle()
    b.primary_model = "Transformer"
    table = row(
        "table",
        "Transformer big",
        "41.8",
        metric="BLEU",
        dataset="WMT 2014",
        setting="English-to-French",
        table="Table 2",
    )
    prose = row(
        "prose",
        "Transformer big",
        "41.0",
        metric="BLEU",
        dataset="WMT 2014 English-to-French translation task",
        table="Reported in the text",
    )
    b.results = [table, prose]
    p = build_plan(b)
    path = tmp_path / "plan.json"
    save_plan(path, p, b)
    deck, report = render_plan(path)
    slide = next(s for s, r in zip(deck.prs.slides, report.slides, strict=True) if "table" in r.result_row_ids)
    visible = " ".join(s.text for s in slide.shapes if s.has_text_frame)
    notes = slide.notes_slide.notes_text_frame.text
    assert "41.8" in visible and "41.0" in visible and "discrepancy" in visible.lower()
    assert "41.8" in notes and "41.0" in notes and "unresolved" in notes.lower()
    assert any(
        cell.text == "41.8"
        for shape in slide.shapes
        if shape.has_table
        for row_ in shape.table.rows
        for cell in row_.cells
    )


def test_figure_notes_can_explain_from_additional_aligned_source_sentences(tmp_path):
    import hashlib

    from PIL import Image

    from presentation_plan import save_plan
    from presentation_render import render_plan

    b = rich_bundle(tmp_path)
    Image.new("RGB", (300, 100), "white").save(tmp_path / "figure.png")
    digest = hashlib.sha256((tmp_path / "figure.png").read_bytes()).hexdigest()
    b.figures[0].image.sha256 = digest
    b.manifest.artifacts["image:pic_1_#_pictures_0.png"].sha256 = digest
    sentences = [
        "The encoder architecture uses local processing to encode the original image patches.",
        "The encoder architecture uses global attention to connect the spatial image representations.",
        "The encoder architecture uses a compressor to reduce representation length before decoding.",
    ]
    for s in b.sources:
        if s.field == "architecture":
            s.text = " ".join(sentences)
    p = build_plan(b, "short")
    path = tmp_path / "plan.json"
    save_plan(path, p, b, artifact_root=tmp_path)
    deck, report = render_plan(path)
    figure_slide, rendered = next((s, r) for s, r in zip(deck.prs.slides, report.slides, strict=True) if r.figure_ids)
    planned = next(s for s in p.slides if s.id == rendered.plan_slide_id)
    body = {x.text for x in planned.statements}
    extra = [text for text in sentences if text not in body]
    assert extra
    assert any(text in figure_slide.notes_slide.notes_text_frame.text for text in extra)


def test_multiple_recorded_values_survive_in_visible_uncertainty_and_notes(tmp_path):
    from presentation_plan import save_plan
    from presentation_render import render_plan

    b = rich_bundle()
    result = row("multiple", "Model", "97%", metric="accuracy", dataset="Test", setting="zero-shot")
    result.row["values"] = ["97%", "95%"]
    result.warnings = ["multiple_values: 97% | 95%"]
    b.results = [result]
    path = tmp_path / "plan.json"
    save_plan(path, build_plan(b), b)
    deck, report = render_plan(path)
    slide = next(s for s, r in zip(deck.prs.slides, report.slides, strict=True) if "multiple" in r.result_row_ids)
    visible = " ".join(s.text for s in slide.shapes if s.has_text_frame)
    assert "97%" in visible and "95%" in visible
    assert "97%" in slide.notes_slide.notes_text_frame.text and "95%" in slide.notes_slide.notes_text_frame.text


def test_short_result_notes_keep_both_selected_setup_facts_and_rating_scale(tmp_path):
    from presentation_evidence import build_evidence
    from presentation_plan import save_plan
    from presentation_render import render_plan

    chunk = {
        "id": "evaluation",
        "section": "Evaluation",
        "pages": [8],
        "text": (
            "We sample results from ten papers for evaluation. Human Rating uses a scale from 1 (worse) to 5 (best)."
        ),
    }
    b = build_evidence(
        {"title": "Rating evaluation", "chunks": [chunk], "relations": []},
        {
            "primary_model": "PaperTalker",
            "field_contexts": {
                "evaluation": {
                    "answer_with_citations": "The evaluation uses Human Rating [E1].",
                    "evidence_ids": {"E1": "evaluation"},
                    "chunks": [chunk],
                }
            },
        },
        "",
    )
    r = row("rating", "PaperTalker", "3.8", metric="Human Rating")
    r.locations = [Location(chunk_id="evaluation", pages=[8])]
    b.results = [r]
    p = build_plan(b, "short")
    result = next(s for s in p.slides if s.purpose == "headline_result")
    assert len([s for s in result.statements if s.origin != "result"]) == 2
    path = tmp_path / "plan.json"
    save_plan(path, p, b)
    deck, report = render_plan(path)
    slide = next(
        s for s, record in zip(deck.prs.slides, report.slides, strict=True) if "rating" in record.result_row_ids
    )
    notes = slide.notes_slide.notes_text_frame.text
    assert "ten papers" in notes and "1 (worse) to 5 (best)" in notes
    assert len(notes.split()) <= 120
