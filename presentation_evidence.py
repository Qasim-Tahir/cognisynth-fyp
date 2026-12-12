"""Versioned, offline evidence bundles for grounded presentations (FYP-59).

New runs require the server's completed manifest. Historical files are accepted only
with --allow-legacy and remain explicitly unbound to a PDF or completed pipeline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from results_table import build_tables

_log = logging.getLogger("presentation_evidence")
SHA = r"^[a-f0-9]{64}$"


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Artifact(Schema):
    path: str
    sha256: str = Field(pattern=SHA)


class RunManifest(Schema):
    schema_version: Literal[1]
    pipeline: Literal["v2"]
    run_id: str = Field(pattern=r"^[a-f0-9-]{36}$")
    stem: str = Field(pattern=r"^[\w-]+$")
    paper_sha256: str = Field(pattern=SHA)
    status: Literal["running", "complete", "failed"]
    started_at: str
    completed_at: str | None
    code_sha256: dict[str, str]
    config_sha256: str = Field(pattern=SHA)
    artifacts: dict[str, Artifact]
    title: str | None = None
    original_filename: str | None = None


class Location(Schema):
    chunk_id: str
    pages: list[int] = Field(default_factory=list)
    section: str = ""
    table: str = ""
    refs: list[str] = Field(default_factory=list)


class Source(Schema):
    id: str
    field: str
    local_id: str
    kind: Literal["chunk", "graph", "figure", "unresolved"]
    text: str
    locations: list[Location] = Field(default_factory=list)
    resolved: bool = False
    warnings: list[str] = Field(default_factory=list)


class Claim(Schema):
    id: str
    field: str
    origin: Literal["field_answer", "legacy_field", "synthesis"]
    text: str
    source_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    checks: dict[str, Any] = Field(default_factory=dict)


class FieldEvidence(Schema):
    answer_with_citations: str | None
    evidence_ids: dict[str, str | list[str]]
    source_ids: list[str]
    selected_chunks: list[dict[str, Any]]
    graph_passages: list[str]
    graph_chunks: list[dict[str, Any]]
    figure_context: list[str]
    figure_refs: list[dict[str, Any]]


class Figure(Schema):
    id: str
    ref: str
    type: str
    caption: str
    pages: list[int]
    source_chunks: list[str]
    image: Artifact | None = None
    warnings: list[str] = Field(default_factory=list)


class Result(Schema):
    id: str
    table: str
    caption: str
    row: dict[str, Any]
    locations: list[Location]
    warnings: list[str] = Field(default_factory=list)


class PaperCitation(Schema):
    authors: list[str] = Field(default_factory=list)
    year: int | None = Field(default=None, ge=1000, le=2999)
    doi: str | None = Field(default=None, pattern=r"^10\.\d{4,9}/\S+$")
    url: str | None = Field(default=None, pattern=r"^https?://[^\s]+$")


class EvidenceBundle(Schema):
    schema_version: Literal[1] = 1
    provenance: Literal["run-bound", "legacy-unbound"]
    run_id: str | None
    paper_sha256: str | None
    title: str
    primary_model: str
    summary_markdown: str
    manifest: RunManifest | None
    field_evidence: dict[str, FieldEvidence]
    paper_citation: PaperCitation | None = None
    claims: list[Claim]
    sources: list[Source]
    results: list[Result]
    figures: list[Figure]
    warnings: list[str]


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _stable_id(scope: str, kind: str, value: Any) -> str:
    content = json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    return f"{scope}:{kind}:{_digest(content)[:24]}"


def _pages(value: Any) -> list[int]:
    if isinstance(value, int) and not isinstance(value, bool):
        return [value] if value > 0 else []
    if isinstance(value, list):
        return sorted({p for item in value for p in _pages(item)})
    # Accept page labels, never numbers in a section title or a passage.
    if isinstance(value, str) and re.fullmatch(r"p\.\s*\d+(?:\s*[,–-]\s*\d+)*", value):
        return sorted({int(p) for p in re.findall(r"\d+", value) if int(p) > 0})
    return []


def _location(chunk: dict) -> Location:
    section = chunk.get("section_path") or chunk.get("section") or ""
    return Location(
        chunk_id=chunk["id"],
        pages=_pages(chunk.get("pages") or chunk.get("page")),
        section=" / ".join(map(str, section)) if isinstance(section, list) else str(section),
        table=str(chunk.get("table_ref") or ""),
        refs=list(chunk.get("refs") or []),
    )


def _citation_ids(text: str) -> list[str]:
    normalized = text.replace("\u200b", "").replace("\u202f", " ").replace("\u00a0", " ")
    ids: list[str] = []
    for marker in re.findall(r"\[[^\]]+\]|\([^)]*\)|【[^】]+】", normalized):
        ids.extend(re.findall(r"\b[EG]\d+\b|chunk_\d+", marker))
    return list(dict.fromkeys(ids))


def _summary_parts(markdown: str) -> tuple[dict[str, str], dict[str, str]]:
    """Read summary sections without stripping citations or rewriting sentences."""
    glance = {}
    for key in ("Core Claim", "Key Method", "Best Result", "Why It Matters"):
        match = re.search(rf"\*\*{key}:?\*\*:?\s*(.+)", markdown)
        if match:
            glance[key] = match[1]
    fields = {}
    for match in re.finditer(r"^#{2,3}\s+(.+?)\s*\n(.*?)(?=^#{1,3}\s|\Z)", markdown, re.M | re.S):
        name, body = match[1].strip().lower(), match[2].strip()
        if name not in ("at a glance", "field-by-field breakdown") and body:
            fields[name] = body
    return glance, fields


def _source(scope: str, field: str, eid: str, context: dict, chunks: dict[str, dict]) -> Source:
    ids = context.get("evidence_ids", {}).get(eid)
    if eid.startswith("chunk_"):
        ids = [eid]
    elif isinstance(ids, str):
        ids = [ids]
    if not isinstance(ids, list):
        ids = []
    locations = [_location(chunks[cid]) for cid in ids if cid in chunks]
    graph_facts = context.get("graph", [])
    selected = {c["id"]: c for c in context.get("chunks", []) if isinstance(c, dict) and c.get("id")}
    figure_refs = context.get("figure_refs", [])
    figure_text = context.get("figures", [])
    figure_context = {
        f["id"]: figure_text[i]
        for i, f in enumerate(figure_refs)
        if isinstance(f, dict) and f.get("id") and i < len(figure_text)
    }
    text = ""
    kind: Literal["chunk", "graph", "figure", "unresolved"] = "unresolved"
    if eid.startswith("G"):
        kind = "graph"
        index = int(eid[1:]) - 1
        if isinstance(graph_facts, list) and 0 <= index < len(graph_facts):
            text = str(graph_facts[index])
    elif ids:
        cid = ids[0]
        if cid in figure_context:
            kind, text = "figure", str(figure_context[cid])
        elif cid in chunks:
            kind = "chunk"
            text = str(selected.get(cid, chunks[cid]).get("text", ""))
    warnings = []
    if not ids or len(locations) != len(ids):
        warnings.append("missing_source_chunks")
    if not text:
        warnings.append("missing_evidence_text")
    if any(not loc.pages for loc in locations):
        warnings.append("missing_page_metadata")
    return Source(
        id=f"{scope}:field:{field}:{eid}",
        field=field,
        local_id=eid,
        kind=kind,
        text=text,
        locations=locations,
        resolved=bool(locations and text and "missing_source_chunks" not in warnings),
        warnings=warnings,
    )


def build_evidence(
    graph: dict,
    debug: dict,
    summary: str,
    *,
    manifest: RunManifest | None = None,
    figures: dict | None = None,
    tables: dict | None = None,
) -> EvidenceBundle:
    """Build without clients; preserve cited text, raw result values and incomplete provenance."""
    scope = manifest.run_id if manifest else "legacy-" + _digest(json.dumps(graph, sort_keys=True).encode())[:24]
    warnings = [] if manifest else ["legacy_unbound: artifact hashes do not prove a shared PDF or completed run"]
    if manifest and "import_receipt" in manifest.artifacts:
        warnings.append(
            "imported_cli_run: saved CLI artifacts were bound at import; original run code, configuration "
            "and execution provenance were not recorded. PDF hash, graph/summary corpus and snapshot hashes "
            "were checked during recovery."
        )
    chunks = {c["id"]: c for c in graph.get("chunks", []) if c.get("id")}
    for chunk in debug.get("corpus_chunks", []):
        if chunk.get("id"):
            chunks.setdefault(chunk["id"], chunk)
    claims: list[Claim] = []
    sources: list[Source] = []
    field_evidence = {}
    glance, fields = _summary_parts(summary)
    contexts = debug.get("field_contexts", {})
    for field in dict.fromkeys([*debug.get("field_answers", {}), *contexts, *fields]):
        context = contexts.get(field, {})
        field_chunks = dict(chunks)
        for chunk in [*context.get("chunks", []), *context.get("graph_chunks", []), *context.get("figure_refs", [])]:
            if isinstance(chunk, dict) and chunk.get("id"):
                field_chunks.setdefault(chunk["id"], chunk)
        cited = context.get("answer_with_citations")
        text = cited if isinstance(cited, str) else debug.get("field_answers", {}).get(field, fields.get(field, ""))
        labels = list(
            dict.fromkeys(
                [
                    *(eid for eid in context.get("evidence_ids", {}) if re.fullmatch(r"[EG]\d+", eid)),
                    *_citation_ids(text),
                ]
            )
        )
        all_sources = [_source(scope, field, eid, context, field_chunks) for eid in labels]
        sources.extend(all_sources)
        graph_passages = context.get("graph", [])
        field_evidence[field] = FieldEvidence(
            answer_with_citations=cited if isinstance(cited, str) else None,
            evidence_ids=context.get("evidence_ids", {}),
            source_ids=[source.id for source in all_sources],
            selected_chunks=context.get("chunks", []),
            graph_passages=graph_passages if isinstance(graph_passages, list) else [str(graph_passages)],
            graph_chunks=context.get("graph_chunks", []),
            figure_context=context.get("figures", []),
            figure_refs=context.get("figure_refs", []),
        )
        if not text:
            continue
        cited_ids = set(_citation_ids(text))
        resolved = [source for source in all_sources if source.local_id in cited_ids]
        claim_warnings = []
        if not cited:
            claim_warnings.append("missing_cited_answer")
        if not resolved:
            claim_warnings.append("no_citations")
        if any(not source.resolved for source in resolved):
            claim_warnings.append("unresolved_citations")
        checks = {key: context[key] for key in ("unsupported_kept", "row_check", "row_repaired") if key in context}
        if checks.get("unsupported_kept"):
            claim_warnings.append("unverified_numbers")
        context_text = " ".join(
            str(chunk.get("text", "")) for chunk in context.get("chunks", []) if isinstance(chunk, dict)
        )
        if re.search(r"human evaluation", text, re.I) and re.search(r"VLM.*evaluat|evaluat.*VLM", context_text, re.I):
            claim_warnings.append("evaluator_kind_unverified")
        origin: Literal["field_answer", "legacy_field", "synthesis"] = "field_answer" if cited else "legacy_field"
        known_fields = {
            "abstract",
            "problem",
            "approach",
            "architecture",
            "training",
            "evaluation",
            "results",
            "comparisons",
            "contributions",
            "implications",
            "conclusion",
        }
        if field not in known_fields and field not in contexts and field not in debug.get("field_answers", {}):
            origin = "synthesis"
            claim_warnings.append("synthesis_provenance_unresolved")
        claims.append(
            Claim(
                id=_stable_id(scope, "claim", [field, text]),
                field=field,
                origin=origin,
                text=text,
                source_ids=[source.id for source in resolved],
                warnings=claim_warnings,
                checks=checks,
            )
        )
    # Synthesis is not assigned the same E/G labels as a field. Preserve its origin explicitly.
    for field, text in glance.items():
        claims.append(
            Claim(
                id=_stable_id(scope, "synthesis", [field, text]),
                field=field,
                origin="synthesis",
                text=text,
                warnings=["synthesis_provenance_unresolved"],
                checks={"unsupported_kept": debug.get("synthesis_unsupported_kept", [])},
            )
        )

    caption_map = {t["label"]: t for t in (tables or {}).values() if t.get("label")}
    results = []
    for table in build_tables(graph, caption_map):
        for row in table.rows:
            raw = asdict(row)
            locations = [_location(chunks[cid]) for cid in row.source_chunks if cid in chunks]
            from presentation_numeric import source_warnings

            row_warnings = list(row.conflicts)
            row_warnings.extend(
                source_warnings(raw, [chunks[cid].get("text", "") for cid in row.source_chunks if cid in chunks])
            )
            if not row.source_chunks or len(locations) != len(row.source_chunks):
                row_warnings.append("missing_source_chunks")
            results.append(
                Result(
                    id=_stable_id(scope, "result", raw),
                    table=table.name,
                    caption=table.caption,
                    row=raw,
                    locations=locations,
                    warnings=row_warnings,
                )
            )
    figure_records = []
    for ref, figure in (figures or {}).items():
        if figure.get("skipped") or figure.get("duplicate_of"):
            warnings.append(f"figure_omitted:{ref}")
            continue
        image = None
        if manifest:
            suffix = f"_{ref.replace('/', '_')}.png"
            candidates = [
                art for key, art in manifest.artifacts.items() if key.startswith("image:") and key.endswith(suffix)
            ]
            if len(candidates) == 1:
                image = candidates[0]
        figure_warnings = []
        if not image:
            figure_warnings.append("missing_bound_image")
        if not figure.get("caption"):
            figure_warnings.append("missing_caption")
        caption = figure.get("caption", "")
        if caption and (
            sum(f.get("caption") == caption for f in (figures or {}).values()) > 1
            or (re.search(r"\bleft\b", caption, re.I) and re.search(r"\bright\b", caption, re.I))
        ):
            figure_warnings.append("caption_covers_multiple_assets")
        figure_records.append(
            Figure(
                id=_stable_id(scope, "figure", ref),
                ref=ref,
                type=figure.get("type", "UNKNOWN"),
                caption=figure.get("caption", ""),
                pages=_pages(figure.get("pages", [])),
                source_chunks=[cid for cid, chunk in chunks.items() if ref in chunk.get("refs", [])],
                image=image,
                warnings=figure_warnings,
            )
        )
    return EvidenceBundle(
        provenance="run-bound" if manifest else "legacy-unbound",
        run_id=manifest.run_id if manifest else None,
        paper_sha256=manifest.paper_sha256 if manifest else None,
        title=graph.get("title", ""),
        paper_citation=PaperCitation.model_validate(graph["paper_citation"]) if graph.get("paper_citation") else None,
        primary_model=debug.get("primary_model", ""),
        summary_markdown=summary,
        manifest=manifest,
        field_evidence=field_evidence,
        claims=claims,
        sources=sources,
        results=results,
        figures=figure_records,
        warnings=warnings,
    )


def load_evidence(
    manifest_path: Path,
    *,
    expected_run_id: str | None = None,
    expected_paper_sha256: str | None = None,
) -> EvidenceBundle:
    """Validate completed run and every snapshot hash before consuming any evidence."""
    manifest = RunManifest.model_validate_json(manifest_path.read_bytes())
    if manifest.status != "complete" or not manifest.completed_at:
        raise ValueError("Presentation evidence requires a completed run")
    if expected_run_id and manifest.run_id != expected_run_id:
        raise ValueError("Run identity mismatch")
    if expected_paper_sha256 and manifest.paper_sha256 != expected_paper_sha256:
        raise ValueError("Paper identity mismatch")
    required = {"pdf", "parsed", "graph", "summary", "summary_debug", "figures", "tables"}
    if not required.issubset(manifest.artifacts):
        raise ValueError("Completed run is missing required artifacts")
    root = manifest_path.parent.resolve()
    payloads = {}
    for key, artifact in manifest.artifacts.items():
        relative = Path(artifact.path)
        file = root / relative
        if relative.is_absolute() or ".." in relative.parts or not file.resolve().is_relative_to(root):
            raise ValueError(f"Unsafe artifact path: {key}")
        # Symlinks can retarget a sealed snapshot after validation.
        if any((root / Path(*relative.parts[:i])).is_symlink() for i in range(1, len(relative.parts) + 1)):
            raise ValueError(f"Symlink artifact: {key}")
        data = file.read_bytes()
        if _digest(data) != artifact.sha256:
            raise ValueError(f"Artifact hash mismatch: {key}")
        payloads[key] = data
    if _digest(payloads["pdf"]) != manifest.paper_sha256 or not payloads["pdf"].startswith(b"%PDF-"):
        raise ValueError("PDF identity mismatch")
    graph = json.loads(payloads["graph"])
    debug = json.loads(payloads["summary_debug"])
    if graph.get("stem") != manifest.stem or (debug.get("title") and graph.get("title") != debug["title"]):
        raise ValueError("Graph and summary paper mismatch")
    return build_evidence(
        graph,
        debug,
        payloads["summary"].decode("utf-8"),
        manifest=manifest,
        figures=json.loads(payloads["figures"]),
        tables=json.loads(payloads["tables"]),
    )


def claim_notes(bundle: EvidenceBundle, claim: Claim) -> str:
    """Cited answer plus namespaced evidence and locations for later speaker notes."""
    sources = {source.id: source for source in bundle.sources}
    lines = [claim.text, "", f"Origin: {claim.origin}; claim: {claim.id}"]
    for source_id in claim.source_ids:
        source = sources[source_id]
        lines.append(f"{source.id}: {source.text}")
        for loc in source.locations:
            lines.append(f"  {loc.chunk_id}; pages={loc.pages}; section={loc.section}; table={loc.table}")
        lines.extend(f"  Warning: {warning}" for warning in source.warnings)
    lines.extend(f"Warning: {warning}" for warning in claim.warnings)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--expected-run-id")
    parser.add_argument("--expected-paper-sha256")
    parser.add_argument("--allow-legacy", action="store_true")
    parser.add_argument("--graph", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--summary-debug", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--json", action="store_true", help="write bundle JSON to stdout")
    args = parser.parse_args(argv)
    try:
        if args.manifest:
            bundle = load_evidence(
                args.manifest, expected_run_id=args.expected_run_id, expected_paper_sha256=args.expected_paper_sha256
            )
        elif args.allow_legacy and args.graph and args.summary and args.summary_debug:
            bundle = build_evidence(
                json.loads(args.graph.read_text()), json.loads(args.summary_debug.read_text()), args.summary.read_text()
            )
        else:
            raise ValueError("Use --manifest, or explicitly --allow-legacy with graph, summary and summary-debug")
        output = bundle.model_dump_json(indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(output, encoding="utf-8")
        if args.json or not args.output:
            print(output)
        return 0
    except (OSError, ValueError, TypeError, KeyError) as exc:
        _log.error("Cannot build presentation evidence: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
