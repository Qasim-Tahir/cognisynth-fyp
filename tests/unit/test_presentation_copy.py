"""Source-preserving presenter copy and historical package identity regressions."""

import json

import pytest

from presentation_copy import display_candidates, display_excerpt
from presentation_evidence import build_evidence
from presentation_plan import build_plan, load_plan, plan_identity, save_plan
from presentation_validate import validate_plan
from tests.unit.test_presentation_plan import rich_bundle


def test_discourse_labels_are_removed_but_dependent_pronouns_are_rejected():
    text = "Second, we introduce an encoder that preserves low memory use under high-resolution input."
    assert display_candidates(text) == [
        (text, "The authors introduce an encoder that preserves low memory use under high-resolution input.")
    ]
    assert not display_candidates("It connects the two previously described components through a compressor.")
    assert not display_candidates("Our work makes three primary contributions:")
    assert not display_candidates("The encoder has features: 1.Capable inputs; 2.Low activation; 3.")


def test_equivalent_condition_keeps_compression_boundary_and_outcome():
    original = (
        "Experiments show that when the number of text tokens is within 10 times that of vision tokens "
        "(i.e., a compression ratio < 10×), the model can achieve decoding (OCR) precision of 97%."
    )
    assert display_candidates(original) == [
        (original, "At a compression ratio < 10×, the model can achieve decoding (OCR) precision of 97%.")
    ]
    assert not display_candidates("OCR precision is 97% ⚠[unverified] under the evaluated conditions.")


def test_context_resolution_uses_the_nearest_encoder_type():
    original = (
        "The first type is a dual-tower encoder, which processes images in parallel. "
        "The second type is tile-based encoding, which divides images into tiles. "
        "Although capable of handling high resolutions, this approach has notable limitations due to its "
        "typically low native encoder resolution (below 512×512), causing fragmentation."
    )
    resolved = [display for intact, display in display_candidates(original) if intact == original]
    assert resolved == [
        "Tile-based encoding: typically low native encoder resolution (below 512×512), causing fragmentation."
    ]
    assert not any("Dual-tower" in display for display in resolved)


@pytest.mark.parametrize("edit", ["The method works on every dataset.", "The method reduces token use."])
def test_arbitrary_display_edits_are_rejected_even_with_updated_identity(edit):
    bundle = rich_bundle()
    plan = build_plan(bundle)
    excerpt = next(x for slide in plan.slides for x in slide.statements if x.display_text)
    excerpt.display_text = edit
    plan.content_id = plan_identity(plan)
    assert "altered_display" in {issue.code for issue in validate_plan(plan, bundle).errors}


def test_display_edits_leave_original_answers_sources_and_conditions_untouched():
    bundle = rich_bundle()
    before = bundle.model_dump_json()
    plan = build_plan(bundle)
    assert bundle.model_dump_json() == before
    selected = [x for s in plan.slides for x in s.statements if x.display_text]
    assert selected
    assert all(display_excerpt(x) == x.display_text for x in selected)
    assert any("512 tokens only on Test" in display_excerpt(x) for x in selected)
    assert validate_plan(plan, bundle).valid


def test_original_qualified_result_wins_over_a_misleading_generated_summary():
    original = (
        "Experiments show that when text has fewer than 13 times the vision tokens "
        "(i.e., a compression ratio < 13×), the model can achieve OCR precision of 88%. "
        "Even at a compression ratio of 27×, OCR accuracy remains at about 40%."
    )
    chunk = {"id": "chunk_00001", "text": original, "pages": [2], "section": "Conclusion"}
    bundle = build_evidence(
        {"title": "Another compression paper", "chunks": [chunk], "relations": []},
        {
            "field_contexts": {
                "conclusion": {
                    "answer_with_citations": "The model preserves 88% OCR precision beyond 27× compression [E1].",
                    "evidence_ids": {"E1": chunk["id"]},
                    "chunks": [chunk],
                }
            }
        },
        "",
    )
    plan = build_plan(bundle)
    conclusion = next(slide for slide in plan.slides if slide.purpose == "conclusion")
    assert all(x.origin == "source" for x in conclusion.statements)
    copy = " ".join(display_excerpt(x) for x in conclusion.statements)
    assert "compression ratio < 13×" in copy and "88%" in copy
    assert "compression ratio of 27×" in copy and "40%" in copy
    assert "beyond 27×" not in copy
    assert validate_plan(plan, bundle).valid


def test_short_opening_pairs_the_motivation_with_the_source_research_question():
    original = (
        "Current models face computational challenges because attention scales quadratically with sequence length. "
        "In summary, this paper explores visual compression as a preliminary research direction. "
        "However, for a document containing 1000 words, how many vision tokens are needed for decoding?"
    )
    chunk = {"id": "chunk_00001", "text": original, "pages": [2], "section": "Introduction"}
    bundle = build_evidence(
        {"title": "Document compression research", "chunks": [chunk], "relations": []},
        {
            "field_contexts": {
                "problem": {
                    "answer_with_citations": "The work explores compression [E1].",
                    "evidence_ids": {"E1": chunk["id"]},
                    "chunks": [chunk],
                }
            }
        },
        "",
    )
    plan = build_plan(bundle, "short")
    opening = next(slide for slide in plan.slides if slide.purpose == "problem_gap")
    points = [display_excerpt(x) for x in opening.statements]
    assert len(points) == 2
    assert "computational challenges" in points[0]
    assert "document containing 1000 words" in points[1] and points[1].endswith("?")
    assert not any("In summary" in point for point in points)
    assert validate_plan(plan, bundle).valid


def test_legacy_packages_without_optional_copy_fields_keep_their_identity(tmp_path):
    bundle = rich_bundle(tmp_path)
    plan = build_plan(bundle)
    for slide in plan.slides:
        for excerpt in slide.statements:
            excerpt.display_text = None
    plan.content_id = plan_identity(plan)
    path = tmp_path / "plan.json"
    save_plan(path, plan, bundle, artifact_root=tmp_path)
    package = json.loads(path.read_text())
    package["evidence"]["manifest"].pop("title", None)
    package["evidence"]["manifest"].pop("original_filename", None)
    for slide in package["plan"]["slides"]:
        for excerpt in slide["statements"]:
            excerpt.pop("display_text", None)
    path.write_text(json.dumps(package))
    assert load_plan(path).plan.content_id == plan.content_id
    package["evidence"]["title"] = "Different paper"
    path.write_text(json.dumps(package))
    with pytest.raises(ValueError, match="evidence hash"):
        load_plan(path)


def test_redundant_figure_location_clause_can_move_to_attribution_without_losing_mechanism():
    original = "The encoder uses stacked self-attention and fully connected layers for both branches, shown in the left and right halves of Figure 1, respectively."
    expected = "The encoder uses stacked self-attention and fully connected layers for both branches."
    assert (original, expected) in display_candidates(original)
    assert (original, original) in display_candidates(original, legacy=True)


def test_concise_copy_retains_conditions_negation_and_exact_values():
    original = "In this work, we achieve 97% precision only under compression below 10×, without recurrence."
    copy = display_candidates(original)[0][1]
    assert copy == "The authors achieve 97% precision only under compression below 10×, without recurrence."


def test_known_unverified_word_joins_are_omitted_instead_of_repaired_by_guessing():
    original = "The method uses sequencealigned recurrence to process the entire input sequence."
    assert not display_candidates(original)
    assert display_candidates(original, legacy=True)


def test_parser_figure_type_is_removed_without_changing_source_or_scale():
    original = "[RESULT_CHART] The human rating results use a scale from 1 (worse) to 5 (best)."
    assert display_candidates(original) == [
        (original, "The human rating results use a scale from 1 (worse) to 5 (best).")
    ]
    assert display_candidates(original, legacy=True) == [(original, original)]
    assert display_candidates("[UNRECOGNIZED_TAG] A rating uses a scale from 1 to 5.") == []
