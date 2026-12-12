"""Real PPTX regression checks for editable evidence, coverage and portable exports."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest
from PIL import Image
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

import export_pptx
from presentation_plan import _excerpt, _slide, build_plan, load_plan, plan_identity, result_text, save_plan
from presentation_render import BODY_PT, NOTES_WORD_LIMIT, TABLE_PT, export_plan, render_plan
from tests.unit.test_presentation_plan import rich_bundle


def test_test_clock_does_not_make_external_background_threads_spin(sleeps):
    import time

    import llm_client

    assert llm_client.time.sleep is not time.sleep
    llm_client.time.sleep(2)
    assert sleeps == [2]


def saved(tmp_path, *, figure=False, profile="standard", transform=None, include_appendix=True):
    bundle = rich_bundle(tmp_path if figure else None)
    if figure:
        Image.new("RGB", (300, 100), "white").save(tmp_path / "figure.png")
        digest = hashlib.sha256((tmp_path / "figure.png").read_bytes()).hexdigest()
        bundle.figures[0].image.sha256 = digest
        bundle.manifest.artifacts["image:pic_1_#_pictures_0.png"].sha256 = digest
    if transform:
        transform(bundle)
    plan = build_plan(bundle, profile, include_appendix=include_appendix)
    path = tmp_path / "saved.json"
    save_plan(path, plan, bundle, artifact_root=tmp_path if figure else None)
    return path, bundle, plan


def notes(slide):
    return slide.notes_slide.notes_text_frame.text


@pytest.mark.parametrize("profile,bounds", [("short", (6, 8)), ("standard", (10, 12))])
def test_default_export_is_a_bounded_presentation_even_with_many_saved_rows(tmp_path, profile, bounds):
    def many_rows(bundle):
        original = bundle.results[0]
        for i in range(100):
            row = original.model_copy(deep=True)
            row.id = f"extra-result-{i}"
            row.row["model"] = f"Baseline {i}"
            bundle.results.append(row)

    path, bundle, plan = saved(tmp_path, figure=True, profile=profile, transform=many_rows, include_appendix=False)
    deck, report = render_plan(path)
    file = tmp_path / "presentation.pptx"
    deck.prs.save(file)
    reopened = Presentation(file)
    assert bounds[0] <= len(reopened.slides) <= bounds[1]
    assert len(reopened.slides) == len(plan.slides) == report.core_slides
    assert report.appendix_slides == report.rendered_appendix_rows == 0
    assert len(load_plan(path).evidence.results) == len(bundle.results) > 100
    visible = "\n".join(shape.text for s in reopened.slides for shape in s.shapes if shape.has_text_frame)
    assert "speaker notes" not in visible.lower()
    assert "excerpt-" not in visible
    assert "[E1]" not in visible
    assert any(shape.has_table or shape.has_chart for s in reopened.slides for shape in s.shapes)
    assert any(shape.shape_type == MSO_SHAPE_TYPE.PICTURE for s in reopened.slides for shape in s.shapes)
    assert report.notes_style == "presenter-v2"
    for slide in reopened.slides:
        assert len(notes(slide).split()) <= NOTES_WORD_LIMIT
        assert not any(
            term in notes(slide)
            for term in (
                "Render warning",
                "Plan slide:",
                "chunk_",
                "excerpt-",
                "SHA-256",
                "Locations:",
                "[unverified]",
                bundle.run_id,
            )
        )


def test_architecture_notes_are_brief_despite_repeated_sources_and_caption_overflow(tmp_path):
    caption = (
        "Figure 1 | The architecture of the model. "
        "The encoder combines a local perception module with a global knowledge module. "
        "A two-layer compressor reduces vision tokens by 16 times before global attention. "
        "The decoder reconstructs text from the compressed vision tokens."
    )

    def repeated_evidence(bundle):
        bundle.figures[0].caption = caption
        claim = next(c for c in bundle.claims if c.field == "architecture")
        claim.text = "The encoder contains a local module [E1]. " * 80
        source = next(s for s in bundle.sources if s.field == "architecture")
        source.text = "The encoder contains a local module. " * 150

    path, bundle, _ = saved(tmp_path, figure=True, transform=repeated_evidence, include_appendix=False)
    version = export_plan(path, tmp_path / "versions")
    report = json.loads((version / "validation.json").read_text())
    reopened = Presentation(version / "deck.pptx")
    index = next(i for i, slide in enumerate(load_plan(path).plan.slides) if slide.purpose == "architecture")
    text = notes(reopened.slides[index])
    assert 1 <= text.count("- ") <= 3
    assert "Source pages: 3." in text
    assert len(text.split()) <= NOTES_WORD_LIMIT
    assert "Render warning" not in text and "claim:" not in text and "Locations:" not in text
    assert report["notes_style"] == "presenter-v2"
    package = load_plan(version / "plan.json")
    assert package.evidence == bundle
    assert len(next(s.text for s in package.evidence.sources if s.field == "architecture")) > 5000
    assert json.loads((version / "evidence.json").read_text()) == bundle.model_dump(mode="json")


def test_default_table_cannot_point_to_raw_fields_missing_from_presenter_notes(tmp_path):
    def overlong(bundle):
        for result in bundle.results:
            result.row["setting"] = "A lengthy experimental condition " * 60

    path, _, _ = saved(tmp_path, transform=overlong, include_appendix=False)
    with pytest.raises(ValueError, match="setting exceeds readable table bounds"):
        export_plan(path, tmp_path / "versions", allow_legacy=True)


def test_default_figures_use_original_bytes_at_full_width_with_fixed_font_bullets(tmp_path):
    from pptx.enum.text import MSO_AUTO_SIZE

    path, bundle, _ = saved(tmp_path, figure=True, include_appendix=False)
    deck, report = render_plan(path)
    for slide, record in zip(deck.prs.slides, report.slides, strict=True):
        if record.layout == "figure_explanation":
            picture = next(shape for shape in slide.shapes if shape.shape_type == MSO_SHAPE_TYPE.PICTURE)
            assert picture.width.inches > 10
            assert picture.width / picture.height == pytest.approx(3, abs=0.001)
            assert hashlib.sha256(picture.image.blob).hexdigest() == bundle.figures[0].image.sha256
        for shape in slide.shapes:
            if not shape.has_text_frame or not shape._element.xpath(".//a:buChar"):
                continue
            assert shape.text_frame.auto_size == MSO_AUTO_SIZE.NONE
            assert all(p.font.size.pt >= BODY_PT for p in shape.text_frame.paragraphs)
            assert "unverified" not in shape.text
            if record.layout == "figure_explanation":
                assert shape.top.inches >= 4.9
    assert any(shape._element.xpath(".//a:buChar") for slide in deck.prs.slides for shape in slide.shapes)


def compact_modes_plan(tmp_path, scope="English / overall"):
    def modes(bundle):
        original = bundle.results[0]
        bundle.results = []
        for mode, tokens, value in (("Small", "100", "0.221"), ("Base", "256", "0.137"), ("Tiny", "64", "0.386")):
            row = original.model_copy(deep=True)
            row.id = "mode-" + mode
            row.row.update(
                model="Model",
                group="Model (end2end)",
                metric="edit distance",
                value=value,
                values=[value],
                higher_is_better="no",
            )
            row.row["setting"] = (
                f"{scope}; Tokens={tokens}; " + ("Valid Tokens=182; " if mode == "Base" else "") + f"Mode={mode}"
            )
            row.warnings = []
            bundle.results.append(row)

    path, bundle, plan = saved(tmp_path, transform=modes, include_appendix=False)
    index = next(i for i, slide in enumerate(plan.slides) if slide.result_row_ids)
    plan.slides[index] = _slide(
        bundle,
        "core",
        "headline_result",
        "Token budgets and edit distance",
        [_excerpt("result", row.id, result_text(row)) for row in bundle.results],
        rows=[r.id for r in bundle.results],
    )
    plan.content_id = plan_identity(plan)
    save_plan(path, plan, bundle)
    return path


def test_core_table_exposes_scope_direction_and_exact_conditions_without_repeated_columns(tmp_path):
    path = compact_modes_plan(tmp_path)
    deck, report = render_plan(path)
    slide, record = next((s, r) for s, r in zip(deck.prs.slides, report.slides, strict=True) if r.result_row_ids)
    grid = next(shape.table for shape in slide.shapes if shape.has_table)
    cells = [[cell.text for cell in row.cells] for row in grid.rows]
    assert cells == [
        ["Mode", "Recorded conditions", "edit distance"],
        ["Tiny", "Tokens=64", "0.386"],
        ["Small", "Tokens=100", "0.221"],
        ["Base", "Tokens=256; Valid Tokens=182", "0.137"],
    ]
    assert record.result_row_ids == ["mode-Tiny", "mode-Small", "mode-Base"]
    context = "\n".join(shape.text for shape in slide.shapes if shape.has_text_frame)
    assert "Model (end2end) · Test" in context
    assert "English / overall; Lower is better" in context
    assert "Table 1; p. 8" in context
    assert "Mode=Base" in notes(slide) and "Valid Tokens=182" in notes(slide)
    assert len(notes(slide).split()) <= NOTES_WORD_LIMIT
    assert all(p.font.size.pt >= BODY_PT for row in grid.rows for cell in row.cells for p in cell.text_frame.paragraphs)


def test_core_table_moves_down_when_its_measure_line_wraps(tmp_path):
    # A measure line one line too long used to refuse the whole deck; it now wraps and the table starts lower.
    scope = "English / overall, normalized net agent runtime over all rounds"
    deck, report = render_plan(compact_modes_plan(tmp_path, scope=scope))
    slide = next(s for s, r in zip(deck.prs.slides, report.slides, strict=True) if r.result_row_ids)
    measure = next(shape for shape in slide.shapes if shape.has_text_frame and scope in shape.text_frame.text)
    table = next(shape for shape in slide.shapes if shape.has_table)
    assert table.top.inches > 2.8
    assert measure.top.inches + measure.height.inches <= table.top.inches
    assert table.top.inches + table.height.inches <= 6.65


@pytest.mark.parametrize("profile", ["short", "standard"])
def test_native_tables_exact_rows_source_notes_and_editability(tmp_path, profile):
    path, bundle, plan = saved(tmp_path, profile=profile)
    deck, report = render_plan(path)
    output = tmp_path / "deck.pptx"
    deck.prs.save(output)
    reopened = Presentation(output)
    assert report.valid
    assert report.expected_appendix_rows == report.rendered_appendix_rows == len(bundle.results)
    expected = Counter(r.id for r in bundle.results)
    appendix = [(s, r) for s, r in zip(reopened.slides, report.slides, strict=True) if r.section == "appendix"]
    assert Counter(rid for _, record in appendix for rid in record.result_row_ids) == expected
    by_id = {r.id: r for r in bundle.results}
    for slide, record in appendix:
        if not record.result_row_ids:
            continue
        grid = next(s.table for s in slide.shapes if s.has_table)
        assert len(grid.rows) == len(record.result_row_ids) + 1
        for i, rid in enumerate(record.result_row_ids, 1):
            original = by_id[rid]
            assert grid.cell(i, 4).text.splitlines()[0] == original.row["value"]
            if original.warnings:
                assert "unverified" in grid.cell(i, 4).text or "multiple values" in grid.cell(i, 4).text
            assert grid.cell(i, 3).text == original.row["setting"]
            assert original.row["model"] in grid.cell(i, 0).text
            raw = notes(slide).split(f": {rid}\n", 1)[1]
            restored, _ = json.JSONDecoder().raw_decode(raw)
            assert restored == original.model_dump(mode="json")
            assert rid in notes(slide) and "source_chunks" in notes(slide)
            assert sum(f": {rid}\n" in notes(other) for other, _ in appendix) == 1
        for row in grid.rows:
            for cell in row.cells:
                assert all(p.font.size.pt >= TABLE_PT for p in cell.text_frame.paragraphs)
    all_notes = "\n".join(notes(s) for s in reopened.slides)
    assert "Render warning" not in all_notes
    assert "97% ⚠[unverified] only on Test" in all_notes
    assert "Locations:" in all_notes and "chunk_" in all_notes
    assert {s.layout for s in plan.slides} >= {"title", "explanation", "results_table", "limitations"}


def test_dense_tables_paginate_without_dropping_or_repeating_rows(tmp_path):
    def dense(bundle):
        template = bundle.results[0]
        bundle.results = [template.model_copy(deep=True) for _ in range(29)]
        for i, result in enumerate(bundle.results):
            result.id = f"dense-row-{i}"
            result.row["model"] = f"Model with descriptive label {i}"
            result.row["value"] = f"{90 + i / 100}%"

    path, bundle, _ = saved(tmp_path, transform=dense)
    deck, report = render_plan(path)
    assert report.rendered_appendix_rows == 29
    records = [s for s in report.slides if s.section == "appendix" and s.result_row_ids]
    assert len(records) > 3  # ten-row planner pages split at readable font sizes.
    assert Counter(rid for s in records for rid in s.result_row_ids) == Counter(r.id for r in bundle.results)
    assert "table_paginated" in {w.code for w in report.warnings}
    for slide in deck.prs.slides:
        for shape in slide.shapes:
            assert shape.left >= 0 and shape.top >= 0
            assert shape.left + shape.width <= deck.prs.slide_width + 3
            assert shape.top + shape.height <= deck.prs.slide_height


def test_overlong_labels_values_and_conflicts_are_kept_in_notes(tmp_path):
    def long(bundle):
        result = bundle.results[0]
        result.row["model"] = "Full model label " * 50
        result.row["value"] = "97% ± 0.2% " * 40
        result.row["values"] = ["97%", "95%"]
        result.warnings = ["conflicting_values"]

    path, bundle, _ = saved(tmp_path, transform=long)
    deck, report = render_plan(path)
    assert {w.code for w in report.warnings} >= {"table_label_in_notes", "result_uncertainty"}
    row = bundle.results[0]
    selected = [(s, r) for s, r in zip(deck.prs.slides, report.slides, strict=True) if row.id in r.result_row_ids]
    assert selected
    for slide, record in selected:
        assert row.row["model"] in notes(slide) and row.row["value"] in notes(slide)
        assert row.id + ":model" in record.notes_only
        assert "conflicting_values" in notes(slide)
        table = next(s.table for s in slide.shapes if s.has_table)
        assert any("model in notes" in table.cell(i, 0).text for i in range(1, len(table.rows)))


def test_original_image_bytes_aspect_caption_and_page_preserved(tmp_path):
    path, bundle, _ = saved(tmp_path, figure=True)
    deck, report = render_plan(path)
    pictures = []
    for slide, record in zip(deck.prs.slides, report.slides, strict=True):
        for shape in slide.shapes:
            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                pictures.append(shape)
                assert shape.width / shape.height == pytest.approx(3, abs=0.001)
                assert hashlib.sha256(shape.image.blob).hexdigest() == bundle.figures[0].image.sha256
                assert bundle.figures[0].caption in notes(slide)
                assert "pages=[3]" in notes(slide)
                assert record.figure_ids == [bundle.figures[0].id]
    assert len(pictures) == 2  # scientific core figure plus full source appendix.


def test_missing_original_is_explicit_and_keeps_caption_and_identity(tmp_path):
    path, bundle, plan = saved(tmp_path, figure=True)
    figure = bundle.figures[0]
    figure.image = None
    plan = build_plan(bundle, include_appendix=True)
    plan.slides.append(_slide(bundle, "appendix", "appendix_figure", figure.caption, [], figures=[figure.id]))
    plan.content_id = plan_identity(plan)
    save_plan(path, plan, bundle)
    deck, report = render_plan(path)
    assert "unavailable_image" in {w.code for w in report.warnings}
    slide = deck.prs.slides[-1]
    assert figure.id in notes(slide) and figure.caption in notes(slide)
    assert "Original figure unavailable" in " ".join(s.text for s in slide.shapes if s.has_text_frame)


def test_hash_valid_but_undecodable_picture_warns_instead_of_silently_disappearing(tmp_path):
    path, bundle, plan = saved(tmp_path, figure=True)
    data = b"not an image"
    (tmp_path / "figure.png").write_bytes(data)
    bundle.figures[0].image.sha256 = hashlib.sha256(data).hexdigest()
    plan = build_plan(bundle)
    save_plan(path, plan, bundle, artifact_root=tmp_path)
    _, report = render_plan(path)
    assert "unavailable_image" in {w.code for w in report.warnings}


@pytest.mark.parametrize("change", ["missing", "duplicate", "wrong_layout"])
def test_valid_but_incomplete_or_duplicate_appendix_is_rejected(tmp_path, change):
    path, bundle, plan = saved(tmp_path)
    appendix = next(s for s in plan.slides if s.purpose == "appendix_results")
    if change == "missing":
        plan.slides.remove(appendix)
    elif change == "duplicate":
        clone = appendix.model_copy(deep=True)
        clone.id = "extra-slide"
        plan.slides.append(clone)
    else:
        appendix.layout = "explanation"
    plan.content_id = plan_identity(plan)
    save_plan(path, plan, bundle)
    with pytest.raises(ValueError, match=r"appendix|layout"):
        render_plan(path)


def test_crowded_and_oversized_excerpts_stay_in_notes_at_readable_font(tmp_path):
    def long(bundle):
        bundle.claims[0].text = "Long complete scientific detail " * 400 + "97% ⚠[unverified] only under condition A."

    path, bundle, _ = saved(tmp_path, transform=long)
    deck, report = render_plan(path)
    assert "detail_in_notes" in {w.code for w in report.warnings}
    assert bundle.claims[0].text in "\n".join(notes(s) for s in deck.prs.slides)
    assert any(record.notes_only for record in report.slides)
    for slide in deck.prs.slides:
        for shape in slide.shapes:
            if shape.has_text_frame and shape.top > 1_500_000 and shape.top < 5_000_000:
                assert all(p.font.size.pt >= TABLE_PT for p in shape.text_frame.paragraphs)


def test_versioned_exports_hash_every_file_and_reopen_without_originals(tmp_path):
    path, bundle, _ = saved(tmp_path, figure=True)
    dest = tmp_path / "versions"
    first = export_plan(path, dest)
    second = export_plan(path, dest)
    assert first != second and first.is_dir() and second.is_dir()
    manifest = json.loads((first / "manifest.json").read_text())
    assert manifest["run_id"] == bundle.run_id and manifest["paper_sha256"] == bundle.paper_sha256
    assert {"plan.json", "evidence.json", "deck.pptx", "validation.json"}.issubset(manifest["artifacts"])
    for name, digest in manifest["artifacts"].items():
        assert hashlib.sha256((first / name).read_bytes()).hexdigest() == digest
    (tmp_path / "figure.png").unlink()
    path.unlink()
    package = load_plan(first / "plan.json")
    assert package.evidence == bundle
    deck, report = render_plan(first / "plan.json")
    assert report.valid and len(deck.prs.slides) == len(Presentation(first / "deck.pptx").slides)
    assert json.loads((first / "validation.json").read_text())["rendered_appendix_rows"] == len(bundle.results)
    assert not list(dest.glob(".presentation-*"))


def test_legacy_requires_opt_in_and_cli_bypasses_pipeline_inputs(tmp_path, monkeypatch, capsys):
    path, _, _ = saved(tmp_path)
    with pytest.raises(ValueError, match="--allow-legacy"):
        export_plan(path, tmp_path / "versions")
    monkeypatch.setattr(export_pptx, "load_inputs", lambda *a: pytest.fail("Legacy inputs read"))
    monkeypatch.setattr(
        "sys.argv",
        ["export_pptx.py", "--plan", str(path), "--artifact-dir", str(tmp_path / "versions"), "--allow-legacy"],
    )
    export_pptx.main()
    deck = Path(capsys.readouterr().out.strip())
    assert deck.is_file() and Presentation(deck).slides


def test_tampered_assets_and_identity_fail_before_publishing(tmp_path):
    path, _, _ = saved(tmp_path, figure=True)
    package = load_plan(path)
    (tmp_path / next(iter(package.assets.values())).path).write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        export_plan(path, tmp_path / "versions")
    assert not (tmp_path / "versions").exists()


def test_failure_cleans_partial_version(tmp_path, monkeypatch):
    path, _, _ = saved(tmp_path)
    import presentation_render

    monkeypatch.setattr(presentation_render, "render_plan", lambda *a: (_ for _ in ()).throw(ValueError("failure")))
    with pytest.raises(ValueError, match="failure"):
        export_plan(path, tmp_path / "versions", allow_legacy=True)
    assert list((tmp_path / "versions").iterdir()) == []


def test_crowded_core_keeps_profile_and_preserves_full_sentences_in_saved_evidence(tmp_path):
    def crowded(bundle):
        bundle.claims[0].text = " ".join(
            f"Condition {i}: " + "Detailed evidence under evaluated conditions " * 10 + "only on Test [E1]."
            for i in range(3)
        )

    path, bundle, _ = saved(tmp_path, transform=crowded)
    deck, report = render_plan(path)
    assert report.core_slides == sum(s.section == "core" for s in deck.package.plan.slides)
    from presentation_plan import sentence_spans

    text = " ".join(s.text for slide in deck.prs.slides for s in slide.shapes if s.has_text_frame)
    retained = deck.package.evidence.model_dump_json()
    assert all(sentence in text or sentence in retained for sentence in sentence_spans(bundle.claims[0].text))


def test_very_long_title_is_explicitly_in_notes(tmp_path):
    def long_title(bundle):
        bundle.title = "Full paper title with qualifying conditions " * 30

    path, bundle, _ = saved(tmp_path, transform=long_title)
    deck, report = render_plan(path)
    assert "title_in_notes" in {w.code for w in report.warnings}
    assert bundle.title in notes(deck.prs.slides[0])
    assert "full_title" in report.slides[0].notes_only


def test_unselected_missing_figures_are_reported(tmp_path):
    def no_image(bundle):
        bundle.figures[0].image = None

    path, bundle, _ = saved(tmp_path, figure=True, transform=no_image)
    _, report = render_plan(path)
    assert any(w.code == "figure_not_selected" and bundle.figures[0].id in w.message for w in report.warnings)


def test_empty_plan_and_invalid_identity_do_not_create_decks(tmp_path):
    from presentation_evidence import build_evidence

    bundle = build_evidence({"title": "", "chunks": [], "relations": []}, {}, "")
    plan = build_plan(bundle)
    path = tmp_path / "plan.json"
    save_plan(path, plan, bundle)
    with pytest.raises(ValueError, match="empty plan"):
        render_plan(path)
    package = json.loads(path.read_text())
    package["plan"]["content_id"] = "modified"
    path.write_text(json.dumps(package))
    with pytest.raises(ValueError, match="identity"):
        render_plan(path)


def test_method_prose_fits_beside_figure_and_keeps_multi_panel_caption_in_notes(tmp_path):
    text = (
        "To generate academic presentation videos, the proposed PaperTalker framework integrates key "
        "components including slide generation using LaTeX code, a focused debugging strategy, "
        "and a Tree Search Visual Choice method [E1][E8]."
    )

    def modify(bundle):
        for claim in bundle.claims:
            if claim.field == "architecture":
                claim.text = text
            elif claim.field == "approach":
                claim.text = "Error: unavailable"
        for source in bundle.sources:
            if source.field in ("approach", "architecture"):
                source.text = text
        bundle.figures[0].caption = "Figure 1: PaperTalker framework and Tree Search Visual Choice components"
        bundle.figures[0].warnings.append("caption_covers_multiple_assets")

    path, bundle, _ = saved(tmp_path, figure=True, profile="short", transform=modify)
    deck, report = render_plan(path)
    slide, _ = next(
        (s, r) for s, r in zip(deck.prs.slides, report.slides, strict=True) if r.section == "core" and r.figure_ids
    )
    visible = " ".join(s.text for s in slide.shapes if s.has_text_frame)
    from export_pptx import strip_citations

    assert strip_citations(text) in visible or strip_citations(text) in notes(slide)
    assert "Panel from the paper's original figure" in visible
    assert bundle.figures[0].caption in notes(slide)
