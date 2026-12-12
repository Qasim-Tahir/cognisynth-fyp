"""Aspect-aware original-figure layout and source attribution."""

import hashlib

import pytest
from PIL import Image
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.util import Inches

from presentation_plan import build_plan, save_plan
from presentation_render import render_plan
from tests.unit.test_presentation_plan import rich_bundle


@pytest.mark.parametrize("dimensions", [(662, 964), (1200, 400), (900, 900)])
def test_figure_uses_more_height_keeps_original_ratio_and_records_source_size(tmp_path, dimensions):
    b = rich_bundle(tmp_path)
    Image.new("RGB", dimensions, "white").save(tmp_path / "figure.png")
    digest = hashlib.sha256((tmp_path / "figure.png").read_bytes()).hexdigest()
    b.figures[0].image.sha256 = digest
    b.manifest.artifacts["image:pic_1_#_pictures_0.png"].sha256 = digest
    p = build_plan(b, "short")
    path = tmp_path / "plan.json"
    save_plan(path, p, b, artifact_root=tmp_path)
    deck, report = render_plan(path)
    slide, record = next((s, r) for s, r in zip(deck.prs.slides, report.slides, strict=True) if r.figure_ids)
    picture = next(s for s in slide.shapes if s.shape_type == MSO_SHAPE_TYPE.PICTURE)
    assert picture.width / picture.height == pytest.approx(dimensions[0] / dimensions[1], rel=1e-5)
    if dimensions[0] < dimensions[1]:
        assert picture.height >= Inches(4.9)
    geometry = record.figure_geometry[record.figure_ids[0]]
    assert (geometry.source_width_px, geometry.source_height_px) == dimensions
    assert geometry.rendered_height_in > 0
    text = " ".join(s.text for s in slide.shapes if s.has_text_frame)
    assert "Figure 1" in text and "p. 3" in text
    assert all(
        s.left >= 0
        and s.top >= 0
        and s.left + s.width <= deck.prs.slide_width + 1
        and s.top + s.height <= deck.prs.slide_height + 1
        for s in slide.shapes
    )


def test_explicit_citation_metadata_survives_export_without_guessing_missing_fields(tmp_path):
    from pptx import Presentation

    from presentation_evidence import build_evidence

    b = build_evidence(
        {
            "title": "A cited paper",
            "chunks": [],
            "relations": [],
            "paper_citation": {"authors": ["Ada Example", "Sam Example"], "year": 2024, "doi": "10.1234/example"},
        },
        {},
        "",
    )
    p = build_plan(b)
    path = tmp_path / "plan.json"
    save_plan(path, p, b)
    deck, _ = render_plan(path)
    deck.prs.save(tmp_path / "deck.pptx")
    title = Presentation(tmp_path / "deck.pptx").slides[0]
    text = " ".join(s.text for s in title.shapes if s.has_text_frame)
    assert "Ada Example" in text and "2024" in text
    assert "10.1234/example" in title.notes_slide.notes_text_frame.text
    links = [
        run.hyperlink.address
        for s in title.shapes
        if s.has_text_frame
        for p in s.text_frame.paragraphs
        for run in p.runs
    ]
    assert "https://doi.org/10.1234/example" in links


def test_missing_citation_is_explicit_instead_of_invented(tmp_path):
    b = rich_bundle()
    p = build_plan(b)
    path = tmp_path / "plan.json"
    save_plan(path, p, b)
    deck, _ = render_plan(path)
    text = " ".join(s.text for s in deck.prs.slides[0].shapes if s.has_text_frame)
    assert "Bibliographic metadata not recorded" in text
