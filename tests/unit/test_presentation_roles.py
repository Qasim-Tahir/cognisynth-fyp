"""Scientific-role selection regressions for the FYP-138 audit."""

import pytest

from presentation_evidence import build_evidence
from presentation_plan import build_plan
from presentation_validate import validate_plan


def role_bundle(field, blocks, answer=None):
    chunks = [
        {"id": f"chunk_{i:05}", "text": text, "pages": [i + 1], "section": section}
        for i, (section, text) in enumerate(blocks)
    ]
    context = {
        "answer_with_citations": answer or " ".join(f"{c['text']} [E{i + 1}]" for i, c in enumerate(chunks)),
        "evidence_ids": {f"E{i + 1}": c["id"] for i, c in enumerate(chunks)},
        "chunks": chunks,
    }
    return build_evidence(
        {"title": "Scientific role fixture", "chunks": chunks, "relations": []},
        {"primary_model": "ProposedNet", "field_contexts": {field: context}},
        "",
    )


@pytest.mark.parametrize("profile", ["short", "standard"])
def test_permission_and_personnel_credits_stay_out_of_scientific_slides(profile):
    permission = "Provided proper attribution is provided, the publisher grants permission to reproduce these figures."
    credits = (
        "Equal contribution. Listing order is random. "
        "Alex proposed replacing recurrence with self-attention and started the effort to evaluate this idea. "
        "Robin designed and implemented the first models and contributed to every aspect of this work."
    )
    scientific = "We propose ProposedNet, a sequence model based entirely on attention without recurrence."
    bundle = role_bundle(
        "contributions", [("Front Matter", permission), ("Abstract", credits), ("Abstract", scientific)]
    )
    before = bundle.model_dump_json()
    plan = build_plan(bundle, profile)
    copy = " ".join(x.text for s in plan.slides for x in s.statements)
    assert "grants permission" not in copy
    assert "Alex proposed" not in copy and "Robin designed" not in copy
    assert scientific in copy
    assert bundle.model_dump_json() == before
    assert credits in " ".join(s.text for s in bundle.sources)
    assert validate_plan(plan, bundle).valid


def test_scientific_author_voice_is_not_treated_as_personnel_credit():
    scientific = "Our contribution is a sparse attention mechanism that reduces memory use on long sequences."
    bundle = role_bundle("contributions", [("3 Method", scientific)])
    plan = build_plan(bundle)
    assert scientific in [x.text for s in plan.slides for x in s.statements]


def test_front_matter_is_excluded_from_problem_selection():
    permission = "The publisher hereby grants permission to reproduce figures with proper attribution."
    problem = "Sequence models require sequential computation, which limits parallel training on long inputs."
    bundle = role_bundle("problem", [("Front Matter", permission), ("1 Introduction", problem)])
    plan = build_plan(bundle)
    opening = next(s for s in plan.slides if s.purpose == "problem")
    assert [x.text for x in opening.statements] == [problem]


def test_credit_only_evidence_cannot_return_through_claim_fallback():
    credit = "Equal contribution. Alex proposed the architecture and implemented the first sequence model."
    bundle = role_bundle(
        "contributions", [("Author contributions", credit)], answer="We propose the architecture [E1]."
    )
    plan = build_plan(bundle)
    assert not any(s.purpose == "contribution" for s in plan.slides)
    assert "unavailable_purpose:contribution" in plan.warnings


def test_unresolved_discourse_pronouns_are_not_presenter_copy():
    from presentation_copy import display_candidates

    assert not display_candidates("However, it lacks personalization and cannot follow the requested identity.")
    assert not display_candidates("Nevertheless, they cannot handle long inputs under these conditions.")


def test_limitations_do_not_relabel_related_work_as_proposed_system():
    baseline = "PriorVideo cannot personalize the presenter and lacks control over the generated slides."
    own = "ProposedNet remains limited to English inputs under the evaluated conditions."
    bundle = role_bundle("implications", [("2 Related work", baseline), ("6 Limitations", own)])
    for profile in ("short", "standard"):
        plan = build_plan(bundle, profile)
        slide = next(s for s in plan.slides if s.purpose == "limitations")
        assert [x.text for x in slide.statements] == [own]
        assert validate_plan(plan, bundle).valid


def test_baseline_only_limitations_are_omitted():
    bundle = role_bundle(
        "implications", [("2 Related work", "PriorVideo cannot personalize the presenter or generate long videos.")]
    )
    plan = build_plan(bundle)
    assert not any(s.purpose == "limitations" for s in plan.slides)
    assert "unavailable_purpose:limitations" in plan.warnings


def test_conclusions_reject_captions_and_intro_history():
    blocks = [
        ("1 Introduction", "Recurrent networks have been established as state of the art for sequence modeling."),
        ("5 Results", "Table 2: Detailed evaluation result of ProposedNet across three baselines."),
        ("7 Conclusion", "We presented ProposedNet, a sequence model that reduces memory use on long inputs."),
    ]
    bundle = role_bundle("conclusion", blocks)
    plan = build_plan(bundle)
    slide = next(s for s in plan.slides if s.purpose == "conclusion")
    assert [x.text for x in slide.statements] == [blocks[-1][1]]
    assert validate_plan(plan, bundle).valid


def test_caption_only_conclusion_falls_back_to_selected_contribution():
    bundle = role_bundle(
        "contributions", [("3 Method", "We propose ProposedNet, a sparse encoder for long document inputs.")]
    )
    from presentation_evidence import Location, Source

    bundle.sources.append(
        Source(
            id="caption",
            field="conclusion",
            local_id="E9",
            kind="chunk",
            resolved=True,
            text="Table 2: Comparison of ProposedNet with existing benchmarks.",
            locations=[Location(chunk_id="caption", section="5 Results", table="Table 2")],
        )
    )
    plan = build_plan(bundle)
    conclusion = next(s for s in plan.slides if s.purpose == "conclusion")
    assert "Comparison of" not in conclusion.takeaway
    assert "conclusion_fallback:selected_findings" in plan.warnings
    assert validate_plan(plan, bundle).valid


def test_failed_figure_alignment_drops_unrelated_fallback(tmp_path):
    from tests.unit.test_presentation_plan import rich_bundle

    bundle = rich_bundle(tmp_path)
    for source in bundle.sources:
        if source.field in ("approach", "architecture"):
            source.text = "As shown in Figure 8, the convolutional encoder connects representations across long paths."
    bundle.figures[0].type = "METHODOLOGY_FIGURE"
    bundle.figures[0].caption = "Figure 1: ProposedNet encoder architecture"
    plan = build_plan(bundle)
    method = next(s for s in plan.slides if s.purpose == "method")
    assert method.figure_ids
    assert not method.statements
    assert f"figure_copy_omitted:{bundle.figures[0].id}:no_aligned_source" in plan.warnings
    assert validate_plan(plan, bundle).valid


def test_plural_figure_references_and_ablation_sources_cannot_align(tmp_path):
    from tests.unit.test_presentation_plan import rich_bundle

    bundle = rich_bundle(tmp_path)
    for source in bundle.sources:
        if source.field in ("approach", "architecture"):
            source.text = (
                "The encoder architecture uses local and global processing, referring to Figures 8 for visualization."
            )
            for location in source.locations:
                location.section = "5 Key ablations"
    bundle.figures[0].type = "METHODOLOGY_FIGURE"
    bundle.figures[0].caption = "Figure 1: encoder architecture"
    plan = build_plan(bundle)
    method = next(s for s in plan.slides if s.purpose == "method")
    assert not method.statements


def test_acknowledgements_in_conclusion_chunk_are_excluded():
    bundle = role_bundle(
        "conclusion",
        [
            (
                "7 Conclusion",
                "Acknowledgements We are grateful to colleagues for their comments and corrections. We presented ProposedNet, a sparse encoder for document extraction.",
            )
        ],
    )
    plan = build_plan(bundle)
    conclusion = next(s for s in plan.slides if s.purpose == "conclusion")
    assert not any("grateful" in x.text for x in conclusion.statements)


def test_positive_scope_and_future_optimism_are_not_limitations():
    bundle = role_bundle(
        "implications",
        [
            (
                "7 Conclusion",
                "ProposedNet is not only an experimental model; it has strong practical capabilities. We believe the model will improve research in the future.",
            )
        ],
    )
    plan = build_plan(bundle)
    assert not any(s.purpose == "limitations" for s in plan.slides)


def test_related_work_achievements_are_not_own_contributions():
    bundle = role_bundle(
        "contributions",
        [
            (
                "2 Related work",
                "Some works introduce agents that replicate top-performing papers and support idea proposal.",
            ),
            (
                "1 Introduction",
                "We introduce ProposedNet, an encoder that handles long documents with sparse attention.",
            ),
        ],
    )
    plan = build_plan(bundle)
    contribution = next(s for s in plan.slides if s.purpose == "contribution")
    assert len(contribution.statements) == 1
    assert contribution.statements[0].text.startswith("We introduce")


def test_historical_display_grammar_remains_replayable_without_selecting_it(tmp_path):
    from presentation_plan import _excerpt, _slide, load_plan, plan_identity, save_plan

    original = "However, it lacks personalization and cannot follow the requested identity."
    bundle = role_bundle("implications", [("2 Related work", original)])
    source = bundle.sources[0]
    plan = build_plan(bundle)
    plan.slides.append(
        _slide(
            bundle,
            "core",
            "limitations",
            "Historical limitation",
            [_excerpt("source", source.id, original, [source.id], original)],
        )
    )
    plan.warnings = [w for w in plan.warnings if not w.startswith("profile_constraint_unmet:")]
    count = len(plan.slides)
    plan.warnings.append(f"profile_constraint_unmet:standard:{count}:expected_10_12")
    plan.content_id = plan_identity(plan)
    path = tmp_path / "historical.json"
    save_plan(path, plan, bundle)
    assert load_plan(path).plan.content_id == plan.content_id
    assert not any(s.purpose == "limitations" for s in build_plan(bundle).slides)


def test_overlapping_architecture_words_do_not_align_a_different_mechanism(tmp_path):
    from tests.unit.test_presentation_plan import rich_bundle

    bundle = rich_bundle(tmp_path)
    for source in bundle.sources:
        if source.field in ("approach", "architecture"):
            source.text = "The convolutional encoder architecture uses local filters to process the input sequence."
    bundle.figures[0].type = "METHODOLOGY_FIGURE"
    bundle.figures[0].caption = "Figure 1: Self-attention encoder architecture"
    plan = build_plan(bundle)
    method = next(s for s in plan.slides if s.purpose == "method")
    assert not method.statements


def test_code_url_digits_do_not_outrank_scientific_conclusions():
    finding = "For translation tasks, ProposedNet can be trained faster than recurrent sequence models."
    bundle = role_bundle(
        "conclusion",
        [
            (
                "7 Conclusion",
                "The code used to train the models is available at https://example.org/tensor2tensor. " + finding,
            )
        ],
    )
    plan = build_plan(bundle)
    conclusion = next(s for s in plan.slides if s.purpose == "conclusion")
    assert [x.text for x in conclusion.statements] == [finding]
