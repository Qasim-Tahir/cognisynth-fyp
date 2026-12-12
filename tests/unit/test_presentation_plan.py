"""Deterministic selection, fidelity, portability and schema checks using synthetic evidence."""

import hashlib
import json

import pytest

from presentation_evidence import Artifact, RunManifest, build_evidence
from presentation_plan import (
    APPENDIX_ROWS,
    DIRECT_EVIDENCE_LIMIT,
    build_plan,
    evidence_identity,
    load_plan,
    main,
    plan_identity,
    result_group_key,
    save_plan,
)
from presentation_validate import main as validation_main
from presentation_validate import validate_plan


def rich_bundle(tmp_path=None):
    answers = {
        "problem": "We study robust document extraction [E1]. Existing systems lack reliable layout handling [E1].",
        "approach": "We propose a token compression method [E1]. The method combines local and global processing [E1].",
        "architecture": "The encoder has a local module [E1]. The decoder has an attention layer [E1].",
        "training": "Training uses 2 GPUs with a fixed batch size [E1].",
        "evaluation": "We evaluate on the held-out Test benchmark [E1].",
        "results": "This is introductory context [E1]. "
        + "Background information [E1]. " * 5
        + "Accuracy improves to 97% ⚠[unverified] only on Test in the zero-shot setting [E1].",
        "contributions": "We introduce a compression procedure for document extraction [E1].",
        "implications": "The evaluation is limited to one benchmark [E1]. Future work must test other layouts [E1].",
        "conclusion": "The method reduces token use under the evaluated conditions [E1].",
    }
    chunks = []
    contexts = {}
    for i, (field, text) in enumerate(answers.items()):
        chunk = {"id": f"chunk_{i:05}", "text": text, "pages": [i + 1], "section": field}
        chunks.append(chunk)
        contexts[field] = {"answer_with_citations": text, "evidence_ids": {"E1": chunk["id"]}, "chunks": [chunk]}
    direct = {
        "id": "chunk_00999",
        "text": "Inference is zero-shot at 512 tokens only on Test.",
        "pages": [8],
        "section": "Evaluation",
    }
    chunks.append(direct)
    contexts["evaluation"]["evidence_ids"]["E2"] = direct["id"]
    contexts["evaluation"]["chunks"].append(direct)
    contexts["results"]["unsupported_kept"] = ["97"]
    relations = []
    for model, value, table in (
        ("Model", "97%", "Table 1"),
        ("Baseline", "95%", "Table 1"),
        ("Model", "97%", "Table 2"),
        ("Without module", "96%", "Table 2"),
    ):
        relations.append(
            {
                "src": model,
                "tgt": "accuracy",
                "type": "SCORED_ON",
                "dataset": "Test",
                "setting": "zero-shot",
                "value": value,
                "higher_is_better": "yes",
                "table": table,
                "pages": [8],
                "source_chunks": ["chunk_00999"],
            }
        )
    graph = {"title": "Synthetic research paper", "stem": "synthetic", "chunks": chunks, "relations": relations}
    debug = {"title": graph["title"], "primary_model": "Model", "field_answers": answers, "field_contexts": contexts}
    figures, manifest = {}, None
    if tmp_path:
        data = b"synthetic original image bytes"
        image = tmp_path / "figure.png"
        image.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        manifest = RunManifest(
            schema_version=1,
            pipeline="v2",
            run_id="00000000-0000-0000-0000-000000000001",
            stem="synthetic",
            paper_sha256="a" * 64,
            status="complete",
            started_at="start",
            completed_at="end",
            code_sha256={},
            config_sha256="b" * 64,
            artifacts={"image:pic_1_#_pictures_0.png": Artifact(path="figure.png", sha256=digest)},
        )
        figures = {
            "#/pictures/0": {"caption": "Figure 1: encoder architecture", "type": "ARCHITECTURE_DIAGRAM", "pages": [3]}
        }
    return build_evidence(
        graph,
        debug,
        "",
        manifest=manifest,
        figures=figures,
        tables={
            "a": {"label": "Table 1", "caption": "Main comparison"},
            "b": {"label": "Table 2", "caption": "Ablation results"},
        },
    )


@pytest.mark.parametrize("profile,bounds", [("short", (6, 8)), ("standard", (10, 12))])
def test_profiles_are_reproducible_and_merge_fields(profile, bounds):
    bundle = rich_bundle()
    a = build_plan(bundle, profile, generated_at="first")
    b = build_plan(bundle, profile, generated_at="second")
    assert a.content_id == b.content_id and a.generated_at != b.generated_at
    assert a.model_dump(exclude={"generated_at"}) == b.model_dump(exclude={"generated_at"})
    core = [s for s in a.slides if s.section == "core"]
    assert bounds[0] <= len(core) <= bounds[1]
    report = validate_plan(a, bundle)
    assert report.valid, report.errors
    assert "scientific support" in report.limitation
    if profile == "short":
        assert any(s.title == "Experimental setting and result" for s in core)
        assert not any(s.purpose == "experimental_setup" for s in core)
    else:
        assert {"gap", "comparison", "ablation"}.issubset(s.purpose for s in core)


def test_unverified_findings_stay_in_evidence_with_an_explicit_omission_flag():
    bundle = rich_bundle()
    plan = build_plan(bundle)
    slide = next(s for s in plan.slides if s.purpose == "headline_result")
    selected = " ".join(s.text for s in slide.statements)
    assert "[unverified]" not in selected
    assert any(w.startswith("omitted_unverified_claim:") for w in plan.warnings)
    assert any("97% ⚠[unverified] only on Test in the zero-shot setting" in c.text for c in bundle.claims)


def test_direct_conditions_missing_from_summary_are_bounded_and_linked():
    bundle = rich_bundle()
    plan = build_plan(bundle)
    core = [s for s in plan.slides if s.section == "core"]
    direct = [x for slide in core for x in slide.statements if x.origin == "source"]
    assert any("512 tokens only on Test" in x.text for x in direct)
    assert len(direct) <= DIRECT_EVIDENCE_LIMIT
    source_ids = {s.id for s in bundle.sources}
    assert all(x.reference_id in source_ids and x.source_ids == [x.reference_id] for x in direct)


def test_missing_fields_do_not_create_filler_or_scientific_claims():
    bundle = build_evidence({"title": "Sparse paper", "chunks": [], "relations": []}, {}, "")
    plan = build_plan(bundle, "standard")
    assert len(plan.slides) == 1 and plan.slides[0].purpose == "title"
    assert any(w.startswith("profile_constraint_unmet") for w in plan.warnings)
    assert validate_plan(plan, bundle).valid
    bundle.title = ""
    empty = build_plan(bundle)
    assert empty.slides == [] and "missing_paper_title" in empty.warnings
    assert validate_plan(empty, bundle).valid


def test_unavailable_sources_remain_flagged_in_the_plan():
    graph = {"title": "Paper", "chunks": [], "relations": []}
    debug = {
        "field_contexts": {
            "problem": {
                "answer_with_citations": "A substantial computational challenge exists [E1].",
                "evidence_ids": {"E1": "chunk_00001"},
            }
        }
    }
    bundle = build_evidence(graph, debug, "")
    plan = build_plan(bundle)
    assert any("unresolved_citations" in w for s in plan.slides for w in s.warnings)
    assert validate_plan(plan, bundle).valid


@pytest.mark.parametrize(
    "key,value",
    [
        ("dataset", "Other"),
        ("setting", "few-shot"),
        ("metric", "F1"),
        ("value", "0.95"),
        ("value", "95 ms"),
        ("higher_is_better", "no"),
        ("higher_is_better", "unknown"),
        ("dataset", ""),
        ("value", "n/a"),
        ("value", "95 ± 1%"),
    ],
)
def test_incompatible_rows_are_not_selected_for_comparison(key, value):
    bundle = rich_bundle()
    bundle.results = [r for r in bundle.results if r.table == "Table 1"]
    bundle.results[1].row[key] = value
    plan = build_plan(bundle, include_appendix=True)
    assert not any(s.purpose in ("comparison", "ablation") for s in plan.slides if s.section == "core")
    assert "no_compatible_result_comparison" in plan.warnings
    appendix = [rid for s in plan.slides if s.purpose == "appendix_results" for rid in s.result_row_ids]
    assert set(appendix) == {r.id for r in bundle.results}
    assert validate_plan(plan, bundle).valid


def test_appendix_paginates_all_rows_and_preserves_conflicts():
    bundle = rich_bundle()
    original = bundle.results[0]
    bundle.results = [original.model_copy(deep=True) for _ in range(APPENDIX_ROWS * 2 + 3)]
    for i, row in enumerate(bundle.results):
        row.id = f"result-{i}"
        row.row["model"] = f"Model-{i}"
    bundle.results[-1].warnings.append("multiple_values: 97% | 98%")
    plan = build_plan(bundle, include_appendix=True)
    slides = [s for s in plan.slides if s.purpose == "appendix_results"]
    assert len(slides) == 3
    assert all(len(s.result_row_ids) <= APPENDIX_ROWS for s in slides)
    ids = [rid for s in slides for rid in s.result_row_ids]
    assert len(ids) == len(set(ids)) == len(bundle.results)
    assert any("multiple_values" in w for s in slides for w in s.warnings)
    assert validate_plan(plan, bundle).valid


def test_saved_plan_reopens_with_copied_images_without_original_artifacts(tmp_path):
    bundle = rich_bundle(tmp_path)
    plan = build_plan(bundle)
    output = tmp_path / "saved/deck.json"
    package = save_plan(output, plan, bundle, artifact_root=tmp_path)
    assert package.assets
    (tmp_path / "figure.png").unlink()
    reopened = load_plan(output)
    assert reopened.plan.content_id == plan.content_id
    assert reopened.evidence == bundle
    assert validate_plan(reopened.plan, reopened.evidence).valid
    asset = next(iter(package.assets.values()))
    (output.parent / asset.path).write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_plan(output)


@pytest.mark.parametrize("change", ["missing_asset", "traversal", "symlink", "hash"])
def test_saved_asset_mapping_is_validated(tmp_path, change):
    bundle = rich_bundle(tmp_path)
    path = tmp_path / "saved/deck.json"
    package = save_plan(path, build_plan(bundle), bundle, artifact_root=tmp_path)
    data = package.model_dump(mode="json")
    fid = next(iter(data["assets"]))
    if change == "missing_asset":
        data["assets"] = {}
    elif change == "traversal":
        data["assets"][fid]["path"] = "../outside.png"
    elif change == "hash":
        data["assets"][fid]["sha256"] = "b" * 64
    else:
        asset = path.parent / data["assets"][fid]["path"]
        asset.unlink()
        asset.symlink_to(tmp_path / "figure.png")
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_plan(path)


def test_save_refuses_missing_or_changed_original_images(tmp_path):
    bundle = rich_bundle(tmp_path)
    plan = build_plan(bundle)
    with pytest.raises(ValueError, match="artifact-root"):
        save_plan(tmp_path / "deck.json", plan, bundle)
    (tmp_path / "figure.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        save_plan(tmp_path / "deck.json", plan, bundle, artifact_root=tmp_path)


@pytest.mark.parametrize(
    "change,code",
    [
        ("duplicate", "duplicate_slide_id"),
        ("reference", "unknown_reference"),
        ("layout", "schema"),
        ("paper", "paper_identity"),
        ("hash", "evidence_identity"),
        ("text", "altered_excerpt"),
        ("takeaway", "takeaway"),
        ("warning", "missing_warning"),
        ("comparison", "incompatible_results"),
        ("content", "content_identity"),
    ],
)
def test_validation_rejects_invalid_saved_or_edited_plans(change, code):
    bundle = rich_bundle()
    plan = build_plan(bundle)
    if change == "duplicate":
        plan.slides.append(plan.slides[0].model_copy(deep=True))
    elif change == "reference":
        plan.slides[0].source_ids.append("missing")
    elif change == "layout":
        plan.slides[0].layout = "unknown"
    elif change == "paper":
        plan.paper_sha256 = "c" * 64
    elif change == "hash":
        plan.evidence_sha256 = "c" * 64
    elif change == "text":
        excerpt = next(x for s in plan.slides for x in s.statements if "only on Test" in x.text)
        excerpt.text = excerpt.text.replace("only on Test", "on Test")
    elif change == "takeaway":
        plan.slides[0].takeaway = "This proves a general solution."
    elif change == "warning":
        for slide in plan.slides:
            slide.warnings = []
        plan.warnings = []
    elif change == "comparison":
        comparison = next(s for s in plan.slides if s.purpose == "comparison")
        comparison.result_row_ids.append(next(r.id for r in bundle.results if r.table == "Table 2"))
    else:
        plan.content_id = "edited"
    if change != "content":
        plan.content_id = plan_identity(plan)
    assert code in {e.code for e in validate_plan(plan, bundle).errors}


def test_duplicate_evidence_and_invented_claim_sources_are_rejected():
    bundle = rich_bundle()
    plan = build_plan(bundle)
    bundle.claims.append(bundle.claims[0].model_copy(deep=True))
    bundle.claims[0].source_ids.append("missing")
    report = validate_plan(plan, bundle)
    assert {"duplicate_evidence_id", "claim_source"}.issubset(e.code for e in report.errors)
    with pytest.raises(ValueError, match="Duplicate"):
        build_plan(bundle)
    bundle.claims.pop()
    with pytest.raises(ValueError, match="unknown source"):
        build_plan(bundle)


def test_legacy_cli_requires_opt_in_and_validation_cli_reopens_package(tmp_path, capsys):
    bundle = rich_bundle()
    evidence = tmp_path / "evidence.json"
    evidence.write_text(bundle.model_dump_json())
    args = ["--evidence", str(evidence), "--profile", "short"]
    assert main(args) == 1
    path = tmp_path / "plan.json"
    assert main([*args, "--allow-legacy", "--output", str(path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["profile"] == "short"
    assert validation_main(["--plan", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["valid"]
    path.write_text("bad")
    assert validation_main(["--plan", str(path)]) == 1
    assert evidence_identity(bundle) == evidence_identity(bundle.model_copy(deep=True))
    with pytest.raises(ValueError, match="Unknown"):
        build_plan(bundle, "other")


def test_error_answers_and_long_sentences_are_not_silently_truncated():
    bundle = rich_bundle()
    claim = next(c for c in bundle.claims if c.field == "problem")
    claim.text = "Error: unavailable"
    conclusion = next(c for c in bundle.claims if c.field == "conclusion")
    conclusion.text = "Under the evaluated conditions " + "the finding remains qualified " * 50 + "[E1]."
    plan = build_plan(bundle)
    assert "field_error:problem" in plan.warnings
    assert not any(x.reference_id == claim.id for s in plan.slides for x in s.statements)
    assert not any(x.text == conclusion.text for s in plan.slides for x in s.statements)
    # Original source wording can still fill a field whose generated answer is oversized.
    assert any(x.origin == "source" for s in plan.slides if s.purpose == "conclusion" for x in s.statements)
    archive = build_plan(bundle, include_appendix=True)
    assert any(x.text == conclusion.text for s in archive.slides for x in s.statements)
    assert validate_plan(plan, bundle).valid


def test_numeric_units_use_exact_shared_conditions_and_do_not_convert_values():
    bundle = rich_bundle()
    row = bundle.results[0]
    row.row["value"] = "1.4×10^{20} FLOPs"
    assert result_group_key(row)[-2] == "FLOPs"
    row.row["value"] = "1.4 ms"
    a = result_group_key(row)
    row.row["value"] = "1.4 s"
    assert a != result_group_key(row)


def test_spaced_decimals_and_math_are_kept_in_whole_sentences():
    text = "Adam uses $beta_1 = 0 . 9$, $beta_2 = 0 . 98$ and $epsilon = 10 -9$. Training uses 4000 steps."
    from presentation_plan import sentence_spans

    spans = sentence_spans(text)
    assert len(spans) == 2
    assert "0 . 9$" in spans[0] and "0 . 98$" in spans[0]
    assert " ".join(spans) == text


def test_method_figure_selects_mechanism_instead_of_evaluation_overview(tmp_path):
    bundle = rich_bundle(tmp_path)
    base = bundle.figures[0]
    bundle.figures = []
    for i, caption in enumerate(
        (
            "Overview of evaluation metrics for the method.",
            "Tree Search Visual Choice combines rule-based proposals with VLM scoring to select a candidate.",
            "Slide visualization of Tree Search Visual Choice before and after refinement.",
        )
    ):
        figure = base.model_copy(deep=True)
        figure.id = f"figure-{i}"
        figure.type = "METHODOLOGY_FIGURE"
        figure.caption = caption
        bundle.figures.append(figure)
    plan = build_plan(bundle, "standard")
    method = next(s for s in plan.slides if s.section == "core" and s.purpose == "method")
    assert method.figure_ids == ["figure-1"]


def test_method_prose_excludes_performance_ablation_and_raw_source_headers():
    bundle = rich_bundle()
    for claim in bundle.claims:
        if claim.field == "approach":
            claim.text = "The system reduces production time by six times. The method uses a tree search module."
        elif claim.field == "architecture":
            claim.text = "We assess the tree search module using an ablation."
    for source in bundle.sources:
        if source.field in ("approach", "architecture"):
            source.text = "Columns: Method | Design | Design\nModel — Design: 4.0"
    plan = build_plan(bundle, "standard")
    method = next(s for s in plan.slides if s.section == "core" and s.purpose == "method")
    assert [s.text for s in method.statements] == ["The method uses a tree search module."]
    assert not any(
        "Columns:" in x.text or "ablation" in x.text
        for s in plan.slides
        if s.section == "core" and s.purpose in ("method", "architecture")
        for x in s.statements
    )
