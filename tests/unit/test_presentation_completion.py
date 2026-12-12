"""Final audit regressions for scientific roles, redundancy and useful supporting results."""

from presentation_plan import build_plan
from presentation_validate import validate_plan
from tests.unit.test_presentation_plan import rich_bundle
from tests.unit.test_presentation_roles import role_bundle
from tests.unit.test_presentation_selection import row


def test_gap_rejects_results_and_caption_fragments_despite_gap_cue_words():
    b = role_bundle(
        "problem",
        [
            ("Introduction", "Existing methods cannot process dense documents without losing text clarity."),
            ("Abstract", "Our model achieves 28.4 BLEU, improving over the existing best results."),
            ("Related works", "Comparison of ProposedNet with existing benchmarks."),
        ],
    )
    slide = next(s for s in build_plan(b).slides if s.purpose == "gap")
    assert all("achieves" not in x.text and "Comparison of" not in x.text for x in slide.statements)
    assert any("cannot process" in x.text for x in slide.statements)


def test_contribution_uses_one_proposal_per_system_and_keeps_distinct_advance():
    b = role_bundle(
        "contributions",
        [
            (
                "Conclusion",
                "We presented ProposedNet, the first model based entirely on attention, replacing recurrent layers.",
            ),
            (
                "Abstract",
                "We propose a new simple network architecture, ProposedNet, based solely on attention mechanisms.",
            ),
            (
                "Introduction",
                "We propose ProposedNet, a model architecture relying entirely on attention instead of recurrence.",
            ),
            ("Introduction", "We introduce a new evaluation benchmark with 101 expert annotated research papers."),
        ],
    )
    slide = next(s for s in build_plan(b).slides if s.purpose == "contribution")
    assert len([s for s in slide.statements if "ProposedNet" in s.text]) == 1
    assert any("101 expert annotated" in s.text for s in slide.statements)


def test_supporting_result_pairs_compression_with_precision_without_changing_headline():
    b = rich_bundle()
    b.results = [
        row(
            f"{metric}-{i}",
            "Model",
            str(value),
            metric=metric,
            dataset="Fox",
            setting=f"Vision Tokens=100; Text Tokens {i * 100 + 600}-{i * 100 + 700}",
            table="Table 2",
        )
        for metric, values in [("compression ratio", [6.7, 9.7, 12.6]), ("precision", [98.5, 96.8, 87.1])]
        for i, value in enumerate(values)
    ]
    p = build_plan(b)
    primary = next(s for s in p.slides if s.purpose == "headline_result")
    supporting = [s for s in p.slides if s.purpose == "supporting_result"]
    assert supporting
    assert set(primary.result_row_ids).isdisjoint(supporting[0].result_row_ids)
    assert "precision" in supporting[0].title.casefold()
    assert p.selection.supporting_row_ids == supporting[0].result_row_ids
    assert not set(p.selection.omitted_row_ids) & set(p.selection.supporting_row_ids)
    assert validate_plan(p, b).valid


def test_future_scope_is_concrete_and_enthusiasm_is_not_a_limitation():
    b = role_bundle(
        "conclusion",
        [
            ("Conclusion", "We are excited about the future and plan to apply the model to other tasks."),
            ("Conclusion", "We plan to extend ProposedNet to input modalities other than text."),
        ],
    )
    slide = next(s for s in build_plan(b).slides if s.purpose == "limitations")
    assert all("excited" not in x.text for x in slide.statements)
    assert any("modalities other than text" in x.text for x in slide.statements)
    assert slide.title == "Future work and scope"


def test_citation_removal_does_not_leave_an_orphaned_as_in_clause():
    from presentation_copy import display_candidates

    text = "Instead of adopting a template slide as in [38], we employ LaTeX for academic slide generation."
    pairs = display_candidates(text)
    assert pairs == [
        (text, "Instead of adopting a template slide, the authors employ LaTeX for academic slide generation.")
    ]
    assert "as in," in display_candidates(text, legacy=True)[0][1]


def test_incomplete_parameter_count_is_omitted_instead_of_given_an_invented_unit():
    from presentation_copy import display_candidates

    text = "Since the first half of encoder uses window attention and only 80M, the activation is acceptable."
    assert not display_candidates(text)
    assert display_candidates(text, legacy=True)


def test_gap_rejects_author_generalization_claim_and_extraction_list_fragment():
    from presentation_copy import display_candidates

    b = role_bundle(
        "problem",
        [
            ("Introduction", "Existing approaches lack support for dense scientific presentations."),
            (
                "Abstract",
                "We show that ProposedNet generalizes well to other tasks with large and limited training data.",
            ),
        ],
    )
    gap = next(s for s in build_plan(b).slides if s.purpose == "gap")
    assert all("generalizes well" not in s.text for s in gap.statements)
    assert not display_candidates(
        "Specifically, academic presentation video generation faces several crucial challenges: a."
    )


def test_figure_notes_explain_the_mechanism_in_the_grounded_caption(tmp_path):
    from presentation_plan import save_plan
    from presentation_render import render_plan

    b = rich_bundle(tmp_path)
    for source in b.sources:
        if source.field == "architecture":
            source.text = "We propose a method called Tree Search Visual Choice to improve slide layout."
    b.figures[0].caption = (
        "Figure 5: Tree Search Visual Choice. It combines a rule-based proposal mechanism "
        "with VLM-based scoring to select the optimal candidate."
    )
    p = build_plan(b, "short")
    path = tmp_path / "plan.json"
    save_plan(path, p, b, artifact_root=tmp_path)
    deck, report = render_plan(path)
    notes = next(
        s.notes_slide.notes_text_frame.text for s, r in zip(deck.prs.slides, report.slides, strict=True) if r.figure_ids
    )
    assert "rule-based proposal mechanism" in notes and "VLM-based scoring" in notes and "optimal candidate" in notes


def test_copy_omits_an_incomplete_enumeration_introduction():
    from presentation_copy import display_candidates

    assert not display_candidates(
        "Specifically, academic presentation video generation faces several crucial challenges: a."
    )


def test_short_setup_prioritizes_the_recorded_sample_over_generic_motivation():
    b = role_bundle(
        "evaluation",
        [
            (
                "Evaluation",
                "We select Fox benchmarks to test compression and explore the potential of optical compression.",
            ),
            (
                "Evaluation",
                "We use the English document portion of Fox and select 100 pages with 600 to 1300 tokens for testing.",
            ),
        ],
    )
    b.results = [
        row(
            "sample",
            "ProposedNet",
            "98.5%",
            metric="precision",
            dataset="Fox",
            setting="Vision Tokens=100; Text Tokens 600-700",
            table="Table 2",
        )
    ]
    result = next(s for s in build_plan(b, "short").slides if s.purpose == "headline_result")
    setup = [s for s in result.statements if s.origin != "result"]
    assert "100 pages" in setup[0].text
