"""Deterministic scientific slide plans and portable evidence packages (FYP-60)."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import Field

from presentation_context import ResultContext, result_contexts
from presentation_evidence import Artifact, EvidenceBundle, Schema, claim_notes, load_evidence
from presentation_selection import (
    SelectionDecision,
    representative_rows,
    select_headline,
    select_supporting,
    setup_match,
    stable_row_key,
)
from presentation_selection import (
    scope as result_scope,
)

_log = logging.getLogger("presentation_plan")
Profile = Literal["short", "standard"]
Layout = Literal["title", "explanation", "figure_explanation", "results_table", "results_chart", "limitations"]
Purpose = Literal[
    "title",
    "problem_gap",
    "problem",
    "gap",
    "contribution",
    "method",
    "architecture",
    "experimental_setup",
    "headline_result",
    "supporting_result",
    "comparison",
    "ablation",
    "limitations",
    "conclusion",
    "appendix_evidence",
    "appendix_results",
    "appendix_figure",
]
PROFILE_BOUNDS = {"short": (6, 8), "standard": (10, 12)}
APPENDIX_ROWS = 10
DIRECT_EVIDENCE_LIMIT = 24
BODY_BUDGET = 900


class Excerpt(Schema):
    id: str
    text: str
    origin: Literal["claim", "source", "result"]
    reference_id: str
    source_ids: list[str] = Field(default_factory=list)
    display_text: str | None = None


class SlidePlan(Schema):
    id: str
    section: Literal["core", "appendix"]
    purpose: Purpose
    title: str
    takeaway: str
    layout: Layout
    statements: list[Excerpt]
    claim_ids: list[str]
    source_ids: list[str]
    result_row_ids: list[str]
    figure_ids: list[str]
    notes: str
    warnings: list[str]


class DeckPlan(Schema):
    schema_version: Literal[1] = 1
    planner_version: Literal["deterministic-v1"] = "deterministic-v1"
    planner_code_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    profile: Profile
    run_id: str | None
    paper_sha256: str | None
    evidence_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    provenance: Literal["run-bound", "legacy-unbound"]
    paper_title: str
    content_id: str
    generated_at: str
    slides: list[SlidePlan]
    warnings: list[str]
    selection: SelectionDecision | None = None
    result_context: dict[str, ResultContext] | None = None


class PlanPackage(Schema):
    schema_version: Literal[1] = 1
    plan: DeckPlan
    evidence: EvidenceBundle
    assets: dict[str, Artifact] = Field(default_factory=dict)


def _hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def evidence_identity(bundle: EvidenceBundle) -> str:
    """Identity of the exact evidence payload, independent of JSON key ordering."""
    payload = bundle.model_dump(mode="json")
    if payload.get("paper_citation") is None:
        payload.pop("paper_citation", None)
    # Optional history labels were added after the original evidence format.
    # Their absence and a null value describe the same historical manifest.
    if payload.get("manifest"):
        for field in ("title", "original_filename"):
            if payload["manifest"].get(field) is None:
                payload["manifest"].pop(field, None)
    return _hash(payload)


def plan_identity(plan: DeckPlan) -> str:
    """Dynamic timestamps are metadata; all selected content and warnings affect identity."""
    payload = plan.model_dump(mode="json", exclude={"generated_at", "content_id"})
    for optional in ("selection", "result_context"):
        if payload.get(optional) is None:
            payload.pop(optional, None)
    if payload.get("selection") and payload["selection"].get("supporting_row_ids") is None:
        payload["selection"].pop("supporting_row_ids", None)
    for slide in payload["slides"]:
        for excerpt in slide["statements"]:
            if excerpt.get("display_text") is None:
                excerpt.pop("display_text", None)
    return _hash(payload)


def sentence_spans(text: str) -> list[str]:
    """Whole original sentences, with list lines separated and no citation/qualifier removal."""
    spans = []
    for line in text.splitlines():
        start = 0
        for match in re.finditer(r"[.!?]\s+(?=[A-Z0-9\"(])", line):
            before, after = line[: match.start()], line[match.end() :]
            # Docling sometimes prints decimals as 0 . 9. Keep the original spelling intact.
            if line[match.start()] == "." and re.search(r"\d\s*$", before) and re.match(r"\d", after):
                continue
            if re.search(r"\b(?:e\.g|i\.e|et al|vs|Fig|Figs|Eq|Eqs|Sec|approx|resp|cf)$", before, re.I):
                continue
            spans.append(line[start : match.start() + 1].strip())
            start = match.end()
        if line[start:].strip():
            spans.append(line[start:].strip())
    return spans


def result_text(result) -> str:
    """Report exact row labels and values, without inventing a ranking or a delta."""
    row = result.row
    line = f"{row.get('model', '')}: {row.get('metric', '')} = {row.get('value', '')}"
    for label, key in (("dataset", "dataset"), ("setting", "setting"), ("source", "table")):
        if row.get(key):
            line += f"; {label}: {row[key]}"
    if row.get("values") and len(row["values"]) > 1:
        line += "; reported values: " + " | ".join(row["values"])
    return line


def result_group_key(result) -> tuple | None:
    """Shared conservative conditions for slide comparisons and numeric validation."""
    from presentation_numeric import compatible_key

    return compatible_key(result)


_FIELDS = {
    "problem_gap": ("problem", "abstract"),
    "problem": ("problem", "abstract"),
    "gap": ("problem", "abstract"),
    "contribution": ("contributions", "approach"),
    "method": ("approach", "architecture"),
    "architecture": ("architecture",),
    "experimental_setup": ("evaluation", "training"),
    "headline_result": ("results", "contributions", "comparisons", "evaluation"),
    "limitations": ("limitations", "implications", "conclusion", "evaluation"),
    "conclusion": ("conclusion",),
}
_CUES = {
    "gap": r"\b(however|limited|existing|prior|lack\w*|challenge\w*|gap|cannot)\b",
    "contribution": r"\b(introduc\w*|propos\w*|contribut\w*|novel|first|develop\w*|quantitative analysis)\b",
    "method": (
        r"\b(method|design|encoder|decoder|module|algorithm|procedure|tree search|visual choice|"
        r"builder|pipeline|code|component|architecture|attention)\b"
    ),
    "architecture": r"\b(architecture|encoder|decoder|module|layer|network|framework|component|builder|pipeline)\b",
    "experimental_setup": (
        r"\b(evaluat\w*|test|dataset|benchmark|train\w*|gpu\w*|tokens|zero-shot|batch|resolution|only)\b"
    ),
    "headline_result": r"\b(achiev\w*|result\w*|accuracy|score|improv\w*|only|under)\b",
    "limitations": (
        r"\b(limit\w*|however|fail\w*|uncertain|future|cannot|caution|only|not evaluated|"
        r"not address\w*|insufficient|alone|not yet|not sufficient|early.stage|"
        r"requires further investigation|plan to)\b"
    ),
}
_TITLES = {
    "problem_gap": "Research problem and gap",
    "problem": "Research problem",
    "gap": "Research gap",
    "contribution": "Contribution",
    "method": "Method",
    "architecture": "Architecture",
    "experimental_setup": "Experimental setting",
    "headline_result": "Headline result",
    "comparison": "Reported comparison",
    "ablation": "Reported ablation",
    "limitations": "Limitations and scope",
    "conclusion": "Conclusion",
}
_SHORT: tuple[Purpose, ...] = (
    "problem_gap",
    "contribution",
    "method",
    "experimental_setup",
    "headline_result",
    "limitations",
    "conclusion",
)
_STANDARD: tuple[Purpose, ...] = (
    "problem",
    "gap",
    "contribution",
    "method",
    "architecture",
    "experimental_setup",
    "headline_result",
    "comparison",
    "ablation",
    "limitations",
    "conclusion",
)


def _normal(text: str) -> str:
    text = re.sub(r"\[[\s\u200b]*[EG]\d+[^\]]*\]|\([EG]\d+\)|【[EG]\d+】", "", text)
    return " ".join(text.split()).casefold()


def _local_citations(text: str) -> set[str]:
    normalized = text.replace("\u200b", "").replace("\u202f", " ").replace("\u00a0", " ")
    return {
        label
        for marker in re.findall(r"\[[^\]]+\]|\([^)]*\)|【[^】]+】", normalized)
        for label in re.findall(r"\b[EG]\d+\b|chunk_\d+", marker)
    }


def _excerpt(
    origin: Literal["claim", "source", "result"],
    reference_id: str,
    text: str,
    source_ids: list[str] | None = None,
    display_text: str | None = None,
) -> Excerpt:
    return Excerpt(
        id="excerpt-" + _hash([origin, reference_id, text])[:24],
        text=text,
        origin=origin,
        reference_id=reference_id,
        source_ids=source_ids or [],
        display_text=display_text,
    )


def _warnings_for(
    bundle: EvidenceBundle, claims: list[str], sources: list[str], rows: list[str], figures: list[str]
) -> list[str]:
    warnings: list[str] = []
    for kind, selected, records in (
        ("claim", claims, bundle.claims),
        ("source", sources, bundle.sources),
        ("result", rows, bundle.results),
        ("figure", figures, bundle.figures),
    ):
        for record in records:
            if record.id in selected:
                warnings.extend(f"{kind}:{record.id}:{warning}" for warning in record.warnings)
                if kind == "claim" and "[unverified]" in getattr(record, "text", ""):
                    warnings.append(f"claim:{record.id}:unverified_marker_present")
    return sorted(set(warnings))


def _slide(
    bundle: EvidenceBundle,
    section: Literal["core", "appendix"],
    purpose: Purpose,
    title: str,
    statements: list[Excerpt],
    *,
    rows: list[str] | None = None,
    figures: list[str] | None = None,
) -> SlidePlan:
    claims = list(dict.fromkeys(s.reference_id for s in statements if s.origin == "claim"))
    sources = list(
        dict.fromkeys(
            [
                *(s.reference_id for s in statements if s.origin == "source"),
                *(sid for s in statements for sid in s.source_ids),
            ]
        )
    )
    rows, figures = rows or [], figures or []
    warnings = _warnings_for(bundle, claims, sources, rows, figures)
    if any(s.origin == "claim" and not s.source_ids for s in statements):
        warnings.append("excerpt_without_local_citation")
    if sum(len(s.text) for s in statements) > BODY_BUDGET:
        warnings.append("body_requires_layout_review")
    notes = ["Traceable references do not establish scientific support."]
    for claim in bundle.claims:
        if claim.id in claims:
            notes.append(claim_notes(bundle, claim))
    for source in bundle.sources:
        if source.id in sources:
            notes.append(f"{source.id}: {source.text}\nLocations: {source.model_dump_json(include={'locations'})}")
    for result in bundle.results:
        if result.id in rows:
            notes.append(
                f"{result.id}: {result_text(result)}\nLocations: "
                + json.dumps([loc.model_dump() for loc in result.locations])
            )
    for figure in bundle.figures:
        if figure.id in figures:
            notes.append(f"{figure.id}: {figure.caption}; pages={figure.pages}; chunks={figure.source_chunks}")
    notes.extend(f"Warning: {warning}" for warning in warnings)
    takeaway = (
        statements[0].text
        if statements
        else (next((f.caption for f in bundle.figures if f.id in figures), bundle.title if purpose == "title" else ""))
    )
    layout: Layout = "explanation"
    if purpose == "title":
        layout = "title"
    elif rows:
        layout = "results_table"
        if purpose in ("comparison", "ablation"):
            from presentation_numeric import chart_verdict

            selected = [r for r in bundle.results if r.id in rows]
            ok, reasons = chart_verdict(selected)
            if ok:
                layout = "results_chart"
            else:
                warnings.extend("chart_unavailable:" + reason for reason in reasons)
    elif figures:
        layout = "figure_explanation"
    elif purpose in ("limitations", "conclusion"):
        layout = "limitations"
    return SlidePlan(
        id="slide-" + _hash([section, purpose, title, [s.id for s in statements], rows, figures])[:24],
        section=section,
        purpose=purpose,
        title=title,
        takeaway=takeaway,
        layout=layout,
        statements=statements,
        claim_ids=claims,
        source_ids=sources,
        result_row_ids=rows,
        figure_ids=figures,
        notes="\n\n".join(notes),
        warnings=warnings,
    )


def _primary(result, primary: str) -> bool:
    def norm(text):
        return re.sub(r"[^a-z0-9]", "", str(text).casefold())

    return bool(primary) and (
        norm(result.row.get("model", "")).startswith(norm(primary))
        or norm(primary) in norm(result.row.get("group", ""))
    )


def _cue_priority(purpose: str, text: str, hits: int) -> int:
    if re.search(r"provided excerpts|excerpts do not|not explicitly", text, re.I):
        return hits - 20
    if purpose in ("problem", "problem_gap") and re.search(
        r"sequential computation|precludes parallelization|bottleneck|quadratic|computational challenge", text, re.I
    ):
        return hits + 35
    if purpose == "problem_gap":
        # A merged opening needs both the motivating constraint and an open
        # research question, rather than two general introductory statements.
        if re.search(r"quadratic|computational challenge", text, re.I):
            return hits + 30
        if "?" in text and re.search(r"how many|how much|whether|why|what|can|needed|require", text, re.I):
            return hits + 25
        return hits
    if purpose == "experimental_setup":
        return (
            25 * len(re.findall(r"\b(benchmarks?|dataset|zero-shot)\b", text, re.I))
            + 20 * len(re.findall(r"\btest\b", text, re.I))
            + 50
            * bool(
                re.search(r"\b(?:sample|select)\w*\b.*\d|\d.*\b(?:pages|sentences|documents|vocabulary)\b", text, re.I)
            )
            + hits
        )
    if purpose in ("method", "architecture"):
        return (
            hits
            + 3 * len(re.findall(r"window attention|global attention|self.attention|compressor|connect\w*", text, re.I))
            - 15
            * bool(
                re.search(r"\b(achiev\w*|attain\w*|outperform\w*|score|assess\w*|evaluat\w*|ablation)\b", text, re.I)
            )
        )
    if purpose == "limitations":
        return hits + 20 * bool(re.search(r"insufficient|cannot|not yet|not sufficient|early.stage", text, re.I))
    if purpose == "conclusion":
        bounded_numeric = bool(
            re.search(r"\d+(?:\.\d+)?\s*(?:%|×|times\b|BLEU\b|tokens\b)", text, re.I)
            and re.search(r"\b(?:when|under|ratio|within)\b", text, re.I)
        )
        return (
            hits
            + 80 * bounded_numeric
            - 30 * bool(re.search(r"\b(?:practical|indispensable|believe|hope)\b", text, re.I))
        )
    if purpose == "headline_result":
        return hits + 10 * bool(re.search(r"human rating|\bBLEU\b|precision|design score", text, re.I))
    return hits


def _role_candidate(bundle, record, original: str, purpose: str) -> bool:
    """Conservative discourse-role checks using retained source context.

    These exclusions do not certify semantic correctness. Final scientific
    acceptance still requires source and rendered-corpus review.
    """
    if purpose not in ("gap", "problem_gap", "limitations", "conclusion", "method", "architecture", "contribution"):
        return True
    if re.match(r"\s*(?:Table|Figure|Fig\.)\s+\d+\s*[:|]", original, re.I):
        return False
    locations = getattr(record, "locations", [])
    if getattr(record, "source_ids", None):
        cited = [source for source in bundle.sources if source.id in record.source_ids]
        # Summary field names cannot override the roles of their actual sources.
        locations = [location for source in cited for location in source.locations]
    sections = " / ".join(location.section for location in locations)
    if locations and all(location.table for location in locations):
        return False
    if purpose in ("gap", "problem_gap"):
        if re.match(r"(?:Comparison of|Detailed evaluation|Top:|Bottom:)\b", original, re.I):
            return False
        if re.search(r"\b(?:we|our|the authors)\b", original, re.I) and re.search(
            r"\b(?:show|demonstrat\w*|generaliz\w*|propos\w*|introduc\w*)\b", original, re.I
        ):
            return False
        return not re.search(r"\b(?:achiev\w*|outperform\w*|attain\w*|BLEU|score)\b", original, re.I)
    if purpose == "contribution":
        if re.search(r"\b(?:related works?|background)\b", sections, re.I):
            return False
        if re.search(r"\b(?:our goal|some works?|prior works?)\b", original, re.I):
            return False
        return bool(
            re.search(r"\b(?:we|our|the authors)\b", original, re.I)
            or (bundle.primary_model and re.search(r"\b" + re.escape(bundle.primary_model) + r"\b", original, re.I))
        )
    if purpose in ("method", "architecture"):
        if re.search(r"\b(?:ablations?|results?|experiments?|related works?|background)\b", sections, re.I):
            return False
        return bool(
            re.search(r"\b(?:architecture|method|agent|encoder|decoder)\b", sections, re.I)
            or (bundle.primary_model and re.search(r"\b" + re.escape(bundle.primary_model) + r"\b", original, re.I))
            or re.match(r"(?:We |Our |The (?:method|model|encoder|decoder|module|authors)\b)", original, re.I)
        )
    if purpose == "limitations":
        if re.search(r"\b(?:not only|generalizes? well|we show that|excited|hope|believe)\b", original, re.I):
            return False
        if not re.search(
            r"\b(?:limited|limitations?|cannot|fails?|insufficient|not yet|not sufficient|"
            r"not evaluated|not addressed|early.stage|requires further investigation|future work|plan to)\b",
            original,
            re.I,
        ):
            return False
        if re.search(r"\b(?:related works?|background|introduction)\b", sections, re.I):
            return False
        # An explicit own-system subject or author/evaluation scope is required
        # when the location does not itself identify a limitations section.
        own_subject = bool(
            bundle.primary_model and re.search(r"\b" + re.escape(bundle.primary_model) + r"\b", original, re.I)
        )
        scoped_subject = bool(
            re.match(
                r"(?:Our |We |The (?:authors|model|method|evaluation|study|experiments?)\b|Future work\b)",
                original,
                re.I,
            )
        )
        return own_subject or scoped_subject or bool(re.search(r"\blimitations?\b", sections, re.I))
    if re.search(r"\b(?:introduction|background|related works?)\b", sections, re.I):
        return False
    if re.search(
        r"\b(?:we hope|we believe|we are excited|we evaluate|our goal|we identify)\b|https?://",
        original,
        re.I,
    ):
        return False
    return bool(
        re.search(r"\bconclusions?\b", sections, re.I)
        or re.search(r"\b(?:we|our|the authors|experiments? show|results? (?:show|demonstrate))\b", original, re.I)
        or (bundle.primary_model and re.search(r"\b" + re.escape(bundle.primary_model) + r"\b", original, re.I))
    )


def _select(
    bundle: EvidenceBundle, purpose: str, used: set[str], direct_left: int, profile: Profile, *, context_rows=None
) -> list[Excerpt]:
    from presentation_copy import display_candidates, scientific_sentence, scientific_source

    fields = _FIELDS[purpose]
    if purpose == "gap":
        fields = (*fields, "architecture")
    if purpose == "method" and profile == "short":
        fields = ("architecture", "approach")
    cue = _CUES.get(purpose)
    candidates = []
    sources = {s.id: s for s in bundle.sources}
    # Prefer the paper's words to generated summaries. Summary answers remain a
    # fallback when the saved run has no usable original source for a field.
    pools: list[tuple[Literal["source", "claim"], list[Any]]] = [
        ("source", list(bundle.sources)),
        ("claim", list(bundle.claims)),
    ]
    for origin, records in pools:
        for record in sorted(records, key=lambda r: r.id):
            if record.field not in fields or record.text.lstrip().startswith("Error:"):
                continue
            if origin == "source" and (
                not record.resolved
                or not direct_left
                or (record.kind != "chunk" and not (purpose == "experimental_setup" and record.kind == "figure"))
            ):
                continue
            if origin == "claim" and record.origin == "synthesis":
                continue
            if origin == "source" and not scientific_source(record):
                continue
            cited_sources = [sources[sid] for sid in getattr(record, "source_ids", []) if sid in sources]
            if cited_sources and not any(scientific_source(source) for source in cited_sources):
                continue
            for position, (original, display) in enumerate(display_candidates(record.text)):
                if not scientific_sentence(original) or not _role_candidate(bundle, record, original, purpose):
                    continue
                # A copied credit cannot return through a summary containing
                # citations to both scientific and attribution-only blocks.
                if origin == "claim" and any(
                    not scientific_source(source)
                    and any(
                        _normal(span) in _normal(original)
                        for span in sentence_spans(source.text)
                        if len(_normal(span).split()) >= 5
                    )
                    for source in cited_sources
                ):
                    continue
                if _normal(display) in used and purpose != "conclusion":
                    continue
                hits = _cue_priority(purpose, display, len(re.findall(cue, display, re.I)) if cue else 0)
                if purpose == "problem" and re.search(r"\b(existing|prior|limited|lack\w*|cannot)\b", display, re.I):
                    continue
                if purpose == "gap" and "below" in display and "resolution" in display:
                    hits += 40
                if purpose == "gap" and "how many vision tokens" in display:
                    hits += 30
                if (
                    purpose == "contribution"
                    and record.field == "approach"
                    and not re.match(r"The authors (?:introduce|provide|develop|present|propose)\b", display)
                ):
                    continue
                if purpose == "experimental_setup" and re.search(
                    r"achiev\w*|attain\w*|surpass|outperform|BLEU|precision|accuracy|compression ratio|"
                    r"stateof|state.of.the|"
                    r"cannot|would be|future|^Since",
                    display,
                    re.I,
                ):
                    continue
                if purpose == "experimental_setup":
                    match = setup_match(original, bundle, context_rows or [])
                    if context_rows and match < -1:
                        # A shared chunk cannot override an explicit other experiment.
                        continue
                    if context_rows and match < 0:
                        selected_chunks = {loc.chunk_id for row in context_rows for loc in row.locations}
                        shared_source = origin == "source" and any(
                            loc.chunk_id in selected_chunks for loc in record.locations
                        )
                        if not shared_source or not re.search(
                            r"\b(?:sample|raters?|participants?|evaluat\w*|train\w*|test)\b", original, re.I
                        ):
                            continue
                        match = 10
                    hits += match
                    hits -= 30 * fields.index(record.field)
                if purpose == "limitations" and re.search(r"actual performance.*(?:higher|better)", display, re.I):
                    continue
                if (
                    purpose in ("gap", "limitations", "contribution", "method", "architecture", "experimental_setup")
                    and hits <= 0
                ):
                    continue
                if purpose == "contribution":
                    locations = getattr(record, "locations", [])
                    hits += 20 * any(re.search(r"\bintroduction\b", loc.section, re.I) for loc in locations)
                if purpose == "contribution" and re.match(r"(?:First|Second|Third),", original):
                    hits += {"First": 100, "Second": 90, "Third": 80}[original.split(",")[0]]
                if purpose == "conclusion":
                    hits += 20 * any(
                        re.search(r"\bconclusions?\b", loc.section, re.I) for loc in getattr(record, "locations", [])
                    )
                    hits += 20 * bool(
                        re.search(r"compression ratio.*(?:precision|accuracy)|accuracy.*%", display, re.I)
                    )
                    hits -= 20 * bool(re.search(r"OmniDocBench|outperform|surpass", display, re.I))
                if purpose == "problem" and re.search(r"quadratic|computational challenge", display, re.I):
                    hits += 20
                if purpose == "problem" and "potential solution" in display:
                    hits += 10
                if purpose == "architecture":
                    hits += 40 * bool(re.search(r"consists|consisting|responsible|decoder is", display, re.I))
                    hits -= 20 * bool(re.search(r"kernel|stride|padding|4096", display, re.I))
                if purpose == "headline_result" and re.search(r"state.of.the.art|best|outperform", display, re.I):
                    continue
                if origin == "source":
                    refs = [record.id]
                else:
                    local = _local_citations(original)
                    refs = [sid for sid in record.source_ids if sid in sources and sources[sid].local_id in local]
                candidates.append(
                    (
                        origin != "source",
                        -hits,
                        fields.index(record.field),
                        position,
                        record.id,
                        _excerpt(origin, record.id, original, refs, display),
                    )
                )
    candidates.sort(key=lambda item: item[:5])
    selected: list[Excerpt] = []
    proposals: set[str] = set()
    for *_, item in candidates:
        if len(selected) >= (3 if purpose == "contribution" else 2):
            break
        if item.origin == "source" and sum(s.origin == "source" for s in selected) >= direct_left:
            continue
        key = _normal(item.display_text or item.text)
        proposal = ""
        if purpose == "contribution" and re.search(r"\b(?:propos\w*|present\w*|introduc\w*|develop\w*|provide)\b", key):
            if bundle.primary_model and re.search(r"\b" + re.escape(bundle.primary_model) + r"\b", key, re.I):
                proposal = "system:" + bundle.primary_model.casefold()
            elif re.search(r"\bfirst\b.*\bbenchmark\b", key):
                proposal = "benchmark"
        if proposal and proposal in proposals:
            continue
        if key not in {_normal(s.display_text or s.text) for s in selected} and (
            key not in used or purpose == "conclusion"
        ):
            selected.append(item)
            used.add(key)
            if proposal:
                proposals.add(proposal)
    return selected


def _figure_copy(
    bundle: EvidenceBundle, figure, used: set[str], direct_left: int, *, allowed_source_ids: set[str] | None = None
) -> list[Excerpt]:
    """Choose explanatory source sentences about the selected figure's subject."""
    from presentation_copy import display_candidates, scientific_source

    mechanism_patterns = {
        "self_attention": r"\bself.attention\b",
        "cross_attention": r"\bcross.attention\b",
        "tree_search": r"\btree.search\b",
        "convolution": r"\bconvolut\w*",
        "recurrence": r"\brecurrent\b",
        "diffusion": r"\bdiffusion\b",
    }

    def mechanisms(text):
        return {name for name, pattern in mechanism_patterns.items() if re.search(pattern, text, re.I)}

    figure_mechanisms = mechanisms(figure.caption)
    figure_numbers = set(re.findall(r"\b(?:Figures?|Figs?\.)\s*(\d+)\b", figure.caption, re.I))
    terms = set(re.findall(r"\b[a-z]{5,}\b", figure.caption.lower())) - {
        "figure",
        "model",
        "performance",
        "different",
        "number",
        "numbers",
        "requiring",
        "practicality",
    }
    focus = set(re.findall(r"\b(\w+) (?:modes|settings|configurations)\b", figure.caption.lower()))
    candidates = []
    for source in bundle.sources:
        if allowed_source_ids is not None and source.id not in allowed_source_ids:
            continue
        if source.kind != "chunk" or not source.resolved or source.field not in ("approach", "architecture"):
            continue
        if not scientific_source(source) or any(
            re.search(r"\b(?:ablations?|related works?|background)\b", location.section, re.I)
            for location in source.locations
        ):
            continue
        for position, (original, display) in enumerate(display_candidates(source.text)):
            # Configuration/mode details cannot stand in for a component diagram.
            if re.search(r"\b(?:modes?|tiles?|local views?|global views?)\b", original, re.I) and not re.search(
                r"\b(?:modes?|tiles?|resolutions?|views?)\b", figure.caption, re.I
            ):
                continue
            sentence_mechanisms = mechanisms(original)
            if figure_mechanisms and sentence_mechanisms and not figure_mechanisms & sentence_mechanisms:
                continue
            mentioned = set(re.findall(r"\b(?:Figures?|Figs?\.)\s*(\d+)\b", original, re.I))
            if mentioned and (not figure_numbers or not mentioned.issubset(figure_numbers)):
                continue
            if re.search(r"\b(?:ablation|outperform\w*|path lengths?|recurrent models?)\b", original, re.I):
                continue
            overlap = len(terms & set(re.findall(r"\b[a-z]{5,}\b", display.lower())))
            if not re.search(
                r"\b(?:is|are|can|consists|design|supports|process\w*|follows|compris\w*|combines|uses|introduc\w*|propos\w*|contains|integrates|employ\w*)\b",
                display,
                re.I,
            ):
                continue
            if focus and not focus & set(display.lower().split()):
                continue
            if overlap >= (1 if focus else 2) and _normal(display) not in used:
                candidates.append(
                    (
                        -overlap,
                        len(display.split()),
                        position,
                        source.id,
                        _excerpt("source", source.id, original, [source.id], display),
                    )
                )
    candidates.sort(key=lambda item: item[:4])
    selected: list[Excerpt] = []
    for *_, item in candidates:
        if len(selected) >= min(2, direct_left):
            break
        key = _normal(item.display_text or item.text)
        if key not in used:
            selected.append(item)
            used.add(key)
    return selected


def build_plan(
    bundle: EvidenceBundle,
    profile: Profile = "standard",
    *,
    generated_at: str | None = None,
    include_appendix: bool = False,
) -> DeckPlan:
    """Select a bounded presentation; the complete evidence appendix is explicit opt-in."""
    if profile not in PROFILE_BOUNDS:
        raise ValueError("Unknown presentation profile")
    bundle = EvidenceBundle.model_validate(bundle.model_dump())
    for records in (bundle.claims, bundle.sources, bundle.results, bundle.figures):
        if len({record.id for record in records}) != len(records):
            raise ValueError("Duplicate evidence IDs")
    known_sources = {source.id for source in bundle.sources}
    if any(sid not in known_sources for claim in bundle.claims for sid in claim.source_ids):
        raise ValueError("Claim refers to an unknown source")
    slides = [_slide(bundle, "core", "title", bundle.title, [])] if bundle.title else []
    warnings = list(bundle.warnings)
    warnings.extend(f"omitted_unverified_claim:{claim.id}" for claim in bundle.claims if "[unverified]" in claim.text)
    if not bundle.title:
        warnings.append("missing_paper_title")
    used: set[str] = set()
    direct_left = DIRECT_EVIDENCE_LIMIT
    used_figures: set[str] = set()
    groups: dict[tuple, list] = {}
    headline_rows, _ = select_headline(bundle)
    for row in sorted(bundle.results, key=stable_row_key):
        key = result_group_key(row)
        if key:
            groups.setdefault(key, []).append(row)
    eligible = [group for group in groups.values() if len({r.row.get("model") for r in group}) >= 2]
    if bundle.primary_model:
        eligible = [group for group in eligible if any(_primary(row, bundle.primary_model) for row in group)]
    for group in eligible:
        group[:] = representative_rows(group, bundle.primary_model)
    eligible.sort(
        key=lambda group: (
            not any(_primary(row, bundle.primary_model) for row in group),
            bool(group[0].warnings),
            stable_row_key(group[0]),
        )
    )
    purposes = _SHORT if profile == "short" else _STANDARD
    for purpose in purposes:
        rows = []
        figures = []
        if purpose in ("comparison", "ablation"):
            group_options = [
                group
                for group in eligible
                if bool(re.search("ablation", group[0].caption + " " + group[0].table, re.I)) == (purpose == "ablation")
            ]
            if (
                purpose == "comparison"
                and headline_rows
                and all(result_group_key(r) == result_group_key(headline_rows[0]) for r in headline_rows)
                and result_group_key(headline_rows[0]) is not None
                and len({r.row.get("model") for r in headline_rows}) >= 2
            ):
                group_options = [headline_rows]
            if group_options:
                rows = [r.id for r in group_options[0][:3]]
                statements = [_excerpt("result", r.id, result_text(r)) for r in group_options[0][:3]]
            else:
                statements = []
        else:
            statements = _select(bundle, purpose, used, direct_left, profile, context_rows=headline_rows)
            direct_left -= sum(s.origin == "source" for s in statements)
            if purpose == "headline_result" and headline_rows:
                direct_left += sum(s.origin == "source" for s in statements)
                rows = [r.id for r in headline_rows]
                statements = [_excerpt("result", r.id, result_text(r)) for r in headline_rows]
            if purpose in ("method", "architecture"):
                kinds = {"ARCHITECTURE_DIAGRAM" if purpose == "architecture" else "METHODOLOGY_FIGURE"}
                if profile == "short" and purpose == "method":
                    kinds.add("ARCHITECTURE_DIAGRAM")
                terms = set(re.findall(r"\b[a-z]{4,}\b", " ".join(s.text.lower() for s in statements)))

                def figure_priority(figure, terms=terms, purpose=purpose):
                    caption = figure.caption.lower()
                    # Evaluation diagrams are not explanations of the proposed mechanism.
                    evaluation = bool(re.search(r"evaluation metrics|benchmark statistics|human evaluation", caption))
                    overview = bool(re.search(r"model architecture|encoder.decoder|overview|framework", caption))
                    mechanism = bool(re.search(r"algorithm|procedure|tree search|visual choice", caption))
                    overlap = len(terms & set(re.findall(r"\b[a-z]{4,}\b", caption)))
                    priority = 20 * mechanism + overlap if purpose == "method" else 20 * overview + overlap
                    priority -= 10 * bool(re.search(r"visualization|before.*after|example output", caption))
                    if profile == "short" and purpose == "method":
                        priority += 40 * (figure.type == "ARCHITECTURE_DIAGRAM" and overview)
                    return evaluation, -priority, bool(figure.warnings), figure.id

                figure_options = sorted(
                    (
                        f
                        for f in bundle.figures
                        if f.type in kinds
                        and f.image
                        and f.caption
                        and f.id not in used_figures
                        and not re.search(
                            r"evaluation metrics|benchmark statistics|human evaluation|visualization|before.*after",
                            f.caption,
                            re.I,
                        )
                        and not (
                            re.search(r"forgetting|memory decay", f.caption, re.I)
                            and not re.search(r"forgetting|memory decay", " ".join(s.text for s in statements), re.I)
                        )
                    ),
                    key=figure_priority,
                )
                if figure_options:
                    figures = [figure_options[0].id]
                    used_figures.update(figures)
                    for item in statements:
                        used.discard(_normal(item.display_text or item.text))
                    direct_left += sum(s.origin == "source" for s in statements)
                    statements = _figure_copy(bundle, figure_options[0], used, direct_left)
                    direct_left -= sum(s.origin == "source" for s in statements)
                    if not statements:
                        warnings.append(f"figure_copy_omitted:{figures[0]}:no_aligned_source")
            if purpose == "conclusion" and not statements:
                # Reuse only already selected findings or scientific contributions,
                # retaining the exact excerpt/source contract and qualifiers.
                fallback = next((slide for slide in slides if slide.purpose == "contribution"), None)
                if fallback:
                    statements = fallback.statements[: min(2, direct_left)]
                    direct_left -= sum(item.origin == "source" for item in statements)
                    if statements:
                        warnings.append("conclusion_fallback:selected_findings")
        if statements or figures:
            title = _TITLES[purpose]
            if purpose == "limitations" and all(
                re.search(r"\b(?:plan to|future work)\b", s.text, re.I) for s in statements
            ):
                title = "Future work and scope"
            if figures:
                caption = next(f.caption for f in bundle.figures if f.id == figures[0])
                first_sentence = sentence_spans(caption)[0] if sentence_spans(caption) else ""
                subject = re.sub(r"^Figure\s+\d+\s*[:|]\s*", "", first_sentence, flags=re.I).rstrip(".")
                if subject and len(subject) <= 48:
                    title = subject
                elif bundle.primary_model:
                    title = f"{bundle.primary_model}: {title.lower()}"
            elif rows and bundle.primary_model:
                metric = str(next(r for r in bundle.results if r.id == rows[0]).row.get("metric", ""))
                candidate = f"{bundle.primary_model}: {metric}"
                if len(candidate) <= 48:
                    title = candidate
            slides.append(_slide(bundle, "core", purpose, title, statements, rows=rows, figures=figures))
        else:
            warnings.append(f"unavailable_purpose:{purpose}")
    # The short profile merges problem/gap and keeps conditions beside the headline result.
    if profile == "short":
        setup = next((s for s in slides if s.purpose == "experimental_setup"), None)
        result = next((s for s in slides if s.purpose == "headline_result"), None)
        if setup and result:
            merged = _slide(
                bundle,
                "core",
                "headline_result",
                "Experimental setting and result",
                [*setup.statements, *result.statements],
                rows=result.result_row_ids,
            )
            slides[slides.index(result)] = merged
            slides.remove(setup)
        if eligible and len(slides) < PROFILE_BOUNDS["short"][1]:
            matching = (
                headline_rows
                and result_group_key(headline_rows[0]) is not None
                and all(result_group_key(r) == result_group_key(headline_rows[0]) for r in headline_rows)
                and len({r.row.get("model") for r in headline_rows}) >= 2
            )
            group = headline_rows if matching else eligible[0][:3]
            comparison = _slide(
                bundle,
                "core",
                "comparison",
                _TITLES["comparison"],
                [_excerpt("result", r.id, result_text(r)) for r in group],
                rows=[r.id for r in group],
            )
            index = next((i for i, s in enumerate(slides) if s.purpose in ("limitations", "conclusion")), len(slides))
            slides.insert(index, comparison)

    low, high = PROFILE_BOUNDS[profile]
    paired_measure = headline_rows and re.search(
        r"compression|precision", str(headline_rows[0].row.get("metric", "")), re.I
    )
    if profile == "standard" and len(slides) < high and (len(slides) < low or paired_measure):
        supporting = select_supporting(bundle, headline_rows)
        if supporting:
            metric = str(supporting[0].row.get("metric", ""))
            extra = _slide(
                bundle,
                "core",
                "supporting_result",
                "Additional result: " + metric,
                [_excerpt("result", r.id, result_text(r)) for r in supporting],
                rows=[r.id for r in supporting],
            )
            index = next((i for i, s in enumerate(slides) if s.purpose in ("limitations", "conclusion")), len(slides))
            slides.insert(index, extra)
    core_count = len(slides)
    if not low <= core_count <= high:
        warnings.append(f"profile_constraint_unmet:{profile}:{core_count}:expected_{low}_{high}")
    if core_count > high:
        raise ValueError("Presentation exceeds the selected profile's slide limit")
    for claim in bundle.claims:
        if claim.text.lstrip().startswith("Error:"):
            warnings.append(f"field_error:{claim.field}")
    if bundle.results and not eligible:
        warnings.append("no_compatible_result_comparison")
    if not include_appendix:
        return _finish_plan(bundle, profile, slides, warnings, generated_at)
    for table in sorted({r.table for r in bundle.results}):
        rows = sorted((r for r in bundle.results if r.table == table), key=lambda r: r.id)
        for start in range(0, len(rows), APPENDIX_ROWS):
            page = rows[start : start + APPENDIX_ROWS]
            slides.append(
                _slide(
                    bundle,
                    "appendix",
                    "appendix_results",
                    f"{table}, rows {start + 1}–{start + len(page)}",
                    [_excerpt("result", r.id, result_text(r)) for r in page],
                    rows=[r.id for r in page],
                )
            )
    for claim in sorted(bundle.claims, key=lambda c: (c.field, c.id)):
        if claim.text.lstrip().startswith("Error:"):
            warnings.append(f"field_error:{claim.field}")
            continue
        spans = list(dict.fromkeys(sentence_spans(claim.text)))
        for start in range(0, len(spans), 3):
            page = [_excerpt("claim", claim.id, text, claim.source_ids) for text in spans[start : start + 3]]
            slides.append(
                _slide(bundle, "appendix", "appendix_evidence", f"{claim.field}, detail {start // 3 + 1}", page)
            )
    for figure in sorted(bundle.figures, key=lambda f: f.id):
        if figure.image and figure.caption:
            slides.append(_slide(bundle, "appendix", "appendix_figure", figure.caption, [], figures=[figure.id]))
    return _finish_plan(bundle, profile, slides, warnings, generated_at)


def _finish_plan(bundle, profile, slides, warnings, generated_at):
    code = b"".join(
        Path(__file__).with_name(file).read_bytes()
        for file in (
            "presentation_plan.py",
            "presentation_selection.py",
            "presentation_context.py",
            "presentation_validate.py",
            "presentation_numeric.py",
            "presentation_copy.py",
            "results_core.py",
            "export_pptx.py",
        )
    )
    _, selection = select_headline(bundle)
    supporting_ids = [
        rid for s in slides if s.section == "core" and s.purpose == "supporting_result" for rid in s.result_row_ids
    ]
    selection.supporting_row_ids = supporting_ids
    selection.omitted_row_ids = sorted(set(selection.omitted_row_ids) - set(supporting_ids))
    if supporting_ids:
        shown_scopes = [result_scope(row) for row in bundle.results if row.id in supporting_ids]
        selection.omitted_scopes = [scope for scope in selection.omitted_scopes if scope not in shown_scopes]
        selection.rationale.append(
            "Supporting slide uses a distinct printed measurement scope, preferring the headline experiment; "
            "values are not combined or treated as a controlled comparison."
        )
    selected_findings = {
        statement.reference_id
        for slide in slides
        if slide.section == "core"
        and slide.purpose in ("headline_result", "supporting_result", "conclusion", "contribution")
        for statement in slide.statements
    }
    finding_ids = {
        record.id
        for records in (bundle.sources, bundle.claims)
        for record in records
        if record.field in ("results", "conclusion", "contributions")
    }
    selection.source_finding_ids = sorted(finding_ids & selected_findings)
    selection.omitted_finding_ids = sorted(finding_ids - selected_findings)
    plan = DeckPlan(
        selection=selection,
        result_context=result_contexts(bundle, {rid for slide in slides for rid in slide.result_row_ids}),
        profile=profile,
        run_id=bundle.run_id,
        paper_sha256=bundle.paper_sha256,
        evidence_sha256=evidence_identity(bundle),
        provenance=bundle.provenance,
        paper_title=bundle.title,
        planner_code_sha256=hashlib.sha256(code).hexdigest(),
        content_id="",
        generated_at=generated_at or datetime.now(UTC).isoformat(),
        slides=slides,
        warnings=sorted(set(warnings)),
    )
    plan.content_id = plan_identity(plan)
    return plan


def save_plan(path: Path, plan: DeckPlan, bundle: EvidenceBundle, *, artifact_root: Path | None = None) -> PlanPackage:
    """Save evidence with the plan and copy referenced original images with verified hashes."""
    from presentation_validate import validate_plan

    report = validate_plan(plan, bundle)
    if not report.valid:
        raise ValueError("Cannot save invalid plan: " + "; ".join(issue.message for issue in report.errors))
    assets = {}
    selected = {fid for slide in plan.slides for fid in slide.figure_ids}
    for figure in bundle.figures:
        if figure.id not in selected or not figure.image:
            continue
        if artifact_root is None:
            raise ValueError("Referenced figures require --artifact-root, or input through --manifest")
        image_path = Path(figure.image.path)
        source = artifact_root / image_path
        if (
            image_path.is_absolute()
            or ".." in image_path.parts
            or not source.resolve().is_relative_to(artifact_root.resolve())
        ):
            raise ValueError("Figure asset escapes its artifact directory")
        if any((artifact_root / Path(*image_path.parts[:i])).is_symlink() for i in range(1, len(image_path.parts) + 1)):
            raise ValueError("Symlink original image")
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != figure.image.sha256:
            raise ValueError("Figure asset hash mismatch")
        relative = f"{path.stem}.assets/{figure.image.sha256}.png"
        dest = path.parent / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        assets[figure.id] = Artifact(path=relative, sha256=figure.image.sha256)
    package = PlanPackage(plan=plan, evidence=bundle, assets=assets)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4()}.tmp")
    temp.write_text(package.model_dump_json(indent=2), encoding="utf-8")
    temp.replace(path)
    return package


def load_plan(path: Path) -> PlanPackage:
    """Reopen the saved package and validate its identities, references and copied images."""
    from presentation_validate import validate_plan

    package = PlanPackage.model_validate_json(path.read_bytes())
    report = validate_plan(package.plan, package.evidence)
    if not report.valid:
        raise ValueError("Invalid saved plan: " + "; ".join(issue.message for issue in report.errors))
    figures = {f.id: f for f in package.evidence.figures}
    selected = {fid for slide in package.plan.slides for fid in slide.figure_ids if figures[fid].image}
    if set(package.assets) != selected:
        raise ValueError("Saved plan is missing or has unexpected image assets")
    for fid, asset in package.assets.items():
        relative = Path(asset.path)
        file = path.parent / relative
        if relative.is_absolute() or ".." in relative.parts or not file.resolve().is_relative_to(path.parent.resolve()):
            raise ValueError("Unsafe saved image path")
        if any((path.parent / Path(*relative.parts[:i])).is_symlink() for i in range(1, len(relative.parts) + 1)):
            raise ValueError("Symlink saved image")
        original = figures[fid].image
        if (
            not original
            or asset.sha256 != original.sha256
            or hashlib.sha256(file.read_bytes()).hexdigest() != asset.sha256
        ):
            raise ValueError("Saved image hash mismatch")
    return package


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--manifest", type=Path)
    inputs.add_argument("--evidence", type=Path)
    parser.add_argument("--profile", choices=list(PROFILE_BOUNDS), default="standard")
    parser.add_argument("--include-appendix", action="store_true", help="add the complete evidence archive")
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--allow-legacy", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        bundle = (
            load_evidence(args.manifest)
            if args.manifest
            else EvidenceBundle.model_validate_json(args.evidence.read_bytes())
        )
        if bundle.provenance == "legacy-unbound" and not args.allow_legacy:
            raise ValueError("Legacy evidence requires explicit --allow-legacy")
        plan = build_plan(bundle, args.profile, include_appendix=args.include_appendix)
        from presentation_validate import validate_plan

        report = validate_plan(plan, bundle)
        if not report.valid:
            raise ValueError("Plan validation failed: " + "; ".join(issue.message for issue in report.errors))
        if args.output:
            save_plan(
                args.output, plan, bundle, artifact_root=args.manifest.parent if args.manifest else args.artifact_root
            )
        if args.json or not args.output:
            print(plan.model_dump_json(indent=2))
        return 0
    except (OSError, ValueError, TypeError, KeyError) as exc:
        _log.error("Cannot plan presentation: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
