"""Structural identity and traceability checks for slide plans, not scientific verification."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

from pydantic import Field, ValidationError

from presentation_evidence import EvidenceBundle, Schema

_log = logging.getLogger("presentation_validate")


class ValidationIssue(Schema):
    code: str
    message: str
    slide_id: str | None = None


class ValidationReport(Schema):
    schema_version: int = 1
    valid: bool
    errors: list[ValidationIssue] = Field(default_factory=list)
    warnings: list[ValidationIssue] = Field(default_factory=list)
    limitation: str = "Reference resolution checks traceability, not scientific support or rendered layout."


def validate_plan(plan: Any, bundle: EvidenceBundle) -> ValidationReport:
    """Check schema, unique IDs, source references, intact excerpts and conservative result groups."""
    from presentation_plan import (
        BODY_BUDGET,
        PROFILE_BOUNDS,
        DeckPlan,
        _warnings_for,
        evidence_identity,
        plan_identity,
        result_group_key,
        result_text,
        sentence_spans,
    )

    errors: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []

    def error(code: str, message: str, slide_id: str | None = None) -> None:
        errors.append(ValidationIssue(code=code, message=message, slide_id=slide_id))

    try:
        # Re-validate instances too: a caller may have edited mutable model attributes.
        plan = DeckPlan.model_validate(plan.model_dump() if isinstance(plan, DeckPlan) else plan)
    except ValidationError as exc:
        return ValidationReport(valid=False, errors=[ValidationIssue(code="schema", message=str(exc))])
    if plan.evidence_sha256 != evidence_identity(bundle):
        error("evidence_identity", "Plan evidence hash differs from the supplied evidence")
    if (plan.run_id, plan.paper_sha256, plan.provenance, plan.paper_title) != (
        bundle.run_id,
        bundle.paper_sha256,
        bundle.provenance,
        bundle.title,
    ):
        error("paper_identity", "Plan and evidence identify different papers or runs")
    if bundle.provenance == "run-bound" and (
        not bundle.manifest
        or bundle.manifest.status != "complete"
        or bundle.manifest.run_id != bundle.run_id
        or bundle.manifest.paper_sha256 != bundle.paper_sha256
    ):
        error("run_binding", "Run-bound evidence lacks a matching completed manifest")
    if bundle.provenance == "legacy-unbound" and (bundle.run_id or bundle.paper_sha256):
        error("legacy_identity", "Legacy evidence cannot assert a completed run/PDF identity")
    if plan.content_id != plan_identity(plan):
        error("content_identity", "Plan content changed without updating its identity")

    claims = {r.id: r for r in bundle.claims}
    sources = {r.id: r for r in bundle.sources}
    rows = {r.id: r for r in bundle.results}
    figures = {r.id: r for r in bundle.figures}
    if plan.result_context is not None:
        from presentation_context import result_contexts

        selected_result_ids = {rid for slide in plan.slides for rid in slide.result_row_ids}
        expected_context = result_contexts(bundle, selected_result_ids)
        if {rid: record.model_dump() for rid, record in plan.result_context.items()} != {
            rid: record.model_dump() for rid, record in expected_context.items()
        }:
            error("result_context", "Measurement units or source conflicts differ from the saved evidence")

    if plan.selection is not None:
        selection = plan.selection
        headline = next((s for s in plan.slides if s.section == "core" and s.purpose == "headline_result"), None)
        selected_ids = headline.result_row_ids if headline else []
        supporting_ids = [
            rid
            for slide in plan.slides
            if slide.section == "core" and slide.purpose == "supporting_result"
            for rid in slide.result_row_ids
        ]
        if (
            (selection.supporting_row_ids or []) != supporting_ids
            or bool(set(supporting_ids) & set(selected_ids))
            or not set(supporting_ids).issubset(rows)
            or selection.selected_row_ids != selected_ids
            or set(selection.omitted_row_ids) != set(rows) - set(selected_ids) - set(supporting_ids)
            or len(selection.selected_row_ids) != len(set(selection.selected_row_ids))
            or len(selection.omitted_row_ids) != len(set(selection.omitted_row_ids))
        ):
            error("selection_identity", "Selection audit differs from the selected headline or omitted evidence")
        if not set(selection.source_finding_ids + selection.omitted_finding_ids).issubset(set(sources) | set(claims)):
            error("selection_identity", "Selection audit refers to unknown source findings")

    for kind, records, index in (
        ("claim", bundle.claims, claims),
        ("source", bundle.sources, sources),
        ("result", bundle.results, rows),
        ("figure", bundle.figures, figures),
    ):
        if len(records) != len(index):
            error("duplicate_evidence_id", f"Duplicate {kind} IDs in evidence")
    for claim in bundle.claims:
        if any(sid not in sources for sid in claim.source_ids):
            error("claim_source", f"Claim {claim.id} refers to an unknown source")
    if len({s.id for s in plan.slides}) != len(plan.slides):
        error("duplicate_slide_id", "Slide IDs must be unique")
    core = [s for s in plan.slides if s.section == "core"]
    low, high = PROFILE_BOUNDS[plan.profile]
    if not low <= len(core) <= high:
        message = f"profile_constraint_unmet:{plan.profile}:{len(core)}:expected_{low}_{high}"
        warnings.append(ValidationIssue(code="profile_constraint", message=message))
        if message not in plan.warnings:
            error("missing_warning", "Unmet profile constraints must be reported")
    if not set(bundle.warnings).issubset(plan.warnings):
        error("missing_warning", "Plan discarded evidence warnings")
    for slide in plan.slides:
        for kind, ids, index in (
            ("claim", slide.claim_ids, claims),
            ("source", slide.source_ids, sources),
            ("result", slide.result_row_ids, rows),
            ("figure", slide.figure_ids, figures),
        ):
            if len(ids) != len(set(ids)):
                error("duplicate_reference", f"Duplicate {kind} references", slide.id)
            for ref in ids:
                if ref not in index:
                    error("unknown_reference", f"Unknown {kind} reference {ref}", slide.id)
        if len({s.id for s in slide.statements}) != len(slide.statements):
            error("duplicate_excerpt_id", "Excerpt IDs must be unique within a slide", slide.id)
        for excerpt in slide.statements:
            reference_index: dict[str, Any]
            if excerpt.origin == "claim":
                reference_index = claims
            elif excerpt.origin == "source":
                reference_index = sources
            else:
                reference_index = rows
            allowed = {"claim": slide.claim_ids, "source": slide.source_ids, "result": slide.result_row_ids}[
                excerpt.origin
            ]
            if excerpt.reference_id not in reference_index or excerpt.reference_id not in allowed:
                error("excerpt_reference", "Excerpt reference is missing or undeclared on its slide", slide.id)
                continue
            record: Any = reference_index[excerpt.reference_id]
            acceptable = (
                [result_text(record)] if excerpt.origin == "result" else [record.text, *sentence_spans(record.text)]
            )
            if excerpt.text not in acceptable:
                error("altered_excerpt", "Excerpt is not an intact original sentence, answer or result row", slide.id)
            if excerpt.display_text is not None:
                from presentation_copy import display_candidates

                # Replay both deterministic grammars so new selection guards do
                # not invalidate immutable historical exports. This proves the
                # wording edit, not the scientific suitability of a selection.
                replayable = display_candidates(record.text) + display_candidates(record.text, legacy=True)
                if (excerpt.text, excerpt.display_text) not in replayable:
                    error("altered_display", "Display edit cannot be replayed from its original evidence", slide.id)
            if not set(excerpt.source_ids).issubset(slide.source_ids):
                error("excerpt_source", "Excerpt sources are not declared on the slide", slide.id)
            if excerpt.origin == "claim" and not set(excerpt.source_ids).issubset(record.source_ids):
                error("excerpt_source", "Excerpt cites a source outside its originating claim", slide.id)
            if excerpt.origin == "source" and excerpt.source_ids != [record.id]:
                error("excerpt_source", "Direct evidence must retain its original source", slide.id)
        expected = _warnings_for(bundle, slide.claim_ids, slide.source_ids, slide.result_row_ids, slide.figure_ids)
        if not set(expected).issubset(slide.warnings):
            error("missing_warning", "Slide discarded source, uncertainty or conflict warnings", slide.id)
        permitted_takeaways = [s.text for s in slide.statements]
        permitted_takeaways.extend(figures[fid].caption for fid in slide.figure_ids if fid in figures)
        if slide.purpose == "title":
            permitted_takeaways.append(bundle.title)
        if not slide.takeaway or slide.takeaway not in permitted_takeaways:
            error("takeaway", "Takeaway must be original selected text or paper metadata", slide.id)
        if slide.layout in ("results_table", "results_chart") and not slide.result_row_ids:
            error("layout_content", "Results layout requires result rows", slide.id)
        if slide.layout == "figure_explanation" and not slide.figure_ids:
            error("layout_content", "Figure layout requires a figure reference", slide.id)
        if slide.layout == "results_chart":
            from presentation_numeric import chart_verdict

            ok, reasons = chart_verdict([rows[rid] for rid in slide.result_row_ids if rid in rows])
            if not ok:
                error("numeric_chart", "; ".join(reasons), slide.id)
        for rid in slide.result_row_ids:
            if rid in rows:
                warnings.append(
                    ValidationIssue(
                        code="upstream_value_unverified",
                        message=f"{rid}: exact selected-row fidelity does not establish extraction correctness",
                        slide_id=slide.id,
                    )
                )
        if slide.purpose in ("comparison", "ablation"):
            selected = [rows[rid] for rid in slide.result_row_ids if rid in rows]
            keys = {result_group_key(row) for row in selected}
            if len({row.row.get("model") for row in selected}) < 2 or len(keys) != 1 or None in keys:
                error(
                    "incompatible_results",
                    "Comparison requires distinct models under matching conditions and units",
                    slide.id,
                )
        if sum(len(s.text) for s in slide.statements) > BODY_BUDGET:
            warnings.append(
                ValidationIssue(code="layout_budget", message="Body needs rendered layout review", slide_id=slide.id)
            )
        warnings.extend(ValidationIssue(code="evidence_warning", message=w, slide_id=slide.id) for w in slide.warnings)
    warnings.extend(ValidationIssue(code="plan_warning", message=w) for w in plan.warnings)
    return ValidationReport(valid=not errors, errors=errors, warnings=warnings)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path, help="saved plan/evidence package")
    args = parser.parse_args(argv)
    from presentation_plan import load_plan

    try:
        package = load_plan(args.plan)
        report = validate_plan(package.plan, package.evidence)
        print(report.model_dump_json(indent=2))
        return 0 if report.valid else 1
    except (OSError, ValueError, TypeError, KeyError) as exc:
        _log.error("Cannot validate presentation: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
