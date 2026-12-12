"""Synthetic offline provenance and evidence contract tests; no model/database calls."""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from presentation_evidence import build_evidence, claim_notes, load_evidence, main


def inputs():
    graph = {
        "stem": "upload",
        "title": "Paper",
        "chunks": [
            {
                "id": "chunk_00001",
                "text": "Accuracy is 97%.",
                "pages": [5],
                "section": "Results",
                "table_ref": "Table 2",
                "refs": ["#/tables/0"],
            },
            {"id": "chunk_00002", "text": "Trained on 2 GPUs.", "pages": [3], "section": "Training"},
            {
                "id": "chunk_00003",
                "text": "A diagram.",
                "pages": [2],
                "section": "Architecture",
                "refs": ["#/pictures/0"],
            },
        ],
        "relations": [
            {
                "src": "Model",
                "tgt": "accuracy",
                "type": "SCORED_ON",
                "value": "97%",
                "values": ["97%", "96%"],
                "table": "Table 2",
                "dataset": "Test",
                "setting": "zero-shot",
                "pages": [5],
                "source_chunks": ["chunk_00001"],
                "higher_is_better": "yes",
            }
        ],
    }
    debug = {
        "title": "Paper",
        "primary_model": "Model",
        "field_answers": {"results": "Accuracy is 97%.", "training": "2 GPUs."},
        "field_contexts": {
            "results": {
                "evidence_ids": {"E1": "chunk_00001", "G1": ["chunk_00001"]},
                "graph": ["Model SCORED_ON accuracy = 97%"],
                "answer_with_citations": "Accuracy is 97% [\u200bE1] (G1).",
                "unsupported_kept": ["98"],
            },
            "training": {"evidence_ids": {"E1": "chunk_00002"}, "answer_with_citations": "Uses 2 GPUs [E1]."},
        },
    }
    summary = "## At a Glance\n- **Core Claim:** Accuracy is 97%.\n\n## Problem\nA problem.\n"
    return graph, debug, summary


def write_run(tmp_path, *, status="complete"):
    graph, debug, summary = inputs()
    files = {
        "pdf": b"%PDF-1.7\nsynthetic",
        "parsed": b"{}",
        "graph": json.dumps(graph).encode(),
        "summary": summary.encode(),
        "summary_debug": json.dumps(debug).encode(),
        "figures": json.dumps(
            {"#/pictures/0": {"type": "ARCHITECTURE_DIAGRAM", "caption": "Figure 1", "pages": [2]}}
        ).encode(),
        "tables": b"{}",
        "image:pic_1_#_pictures_0.png": b"synthetic image",
    }
    manifest = {
        "schema_version": 1,
        "pipeline": "v2",
        "run_id": "00000000-0000-0000-0000-000000000001",
        "stem": "upload",
        "paper_sha256": hashlib.sha256(files["pdf"]).hexdigest(),
        "status": status,
        "started_at": "2026-10-12T00:00:00Z",
        "completed_at": "2026-10-12T00:01:00Z",
        "code_sha256": {},
        "config_sha256": "a" * 64,
        "artifacts": {},
    }
    for key, data in files.items():
        name = key.replace(":", "_")
        (tmp_path / name).write_bytes(data)
        manifest["artifacts"][key] = {"path": name, "sha256": hashlib.sha256(data).hexdigest()}
    file = tmp_path / "manifest.json"
    file.write_text(json.dumps(manifest))
    return file, manifest


def test_citations_are_field_local_and_notes_preserve_real_sources():
    bundle = build_evidence(*inputs())
    results = next(c for c in bundle.claims if c.field == "results")
    training = next(c for c in bundle.claims if c.field == "training")
    assert results.source_ids[0] != training.source_ids[0]
    assert results.text.endswith("[\u200bE1] (G1).")
    source = next(s for s in bundle.sources if s.local_id == "G1")
    assert source.resolved and source.locations[0].pages == [5]
    notes = claim_notes(bundle, results)
    assert "chunk_00001" in notes and "Table 2" in notes and "[\u200bE1]" in notes
    assert "unverified_numbers" in results.warnings
    assert bundle.provenance == "legacy-unbound" and bundle.paper_sha256 is None
    assert bundle.model_dump_json()
    assert bundle.field_evidence["results"].evidence_ids["E1"] == "chunk_00001"


def test_uncited_selected_evidence_is_available_to_the_future_planner():
    graph, debug, summary = inputs()
    context = debug["field_contexts"]["results"]
    context["evidence_ids"]["E2"] = "chunk_00002"
    context["chunks"] = [graph["chunks"][0], graph["chunks"][1]]
    bundle = build_evidence(graph, debug, summary)
    field = bundle.field_evidence["results"]
    assert len(field.selected_chunks) == 2
    source = next(s for s in bundle.sources if s.field == "results" and s.local_id == "E2")
    claim = next(c for c in bundle.claims if c.field == "results")
    assert source.id in field.source_ids and source.id not in claim.source_ids
    assert source.resolved


def test_missing_graph_provenance_and_unknown_citations_stay_unresolved():
    graph, debug, summary = inputs()
    debug["field_contexts"]["results"] = {
        "answer_with_citations": "Claims [G1, E9] 【G2】 and Ref [chunk_99999]; author [21].",
        "evidence_ids": {"G1": "graph", "G2": []},
        "graph": ["A fact", "Another fact"],
    }
    bundle = build_evidence(graph, debug, summary)
    assert all(not s.resolved for s in bundle.sources if s.field == "results")
    assert not any(s.local_id == "21" for s in bundle.sources)
    claim = next(c for c in bundle.claims if c.field == "results")
    assert "unresolved_citations" in claim.warnings
    synthesis = next(c for c in bundle.claims if c.origin == "synthesis")
    assert synthesis.source_ids == [] and "synthesis_provenance_unresolved" in synthesis.warnings


def test_figure_context_and_structured_result_rows_are_retained():
    graph, debug, summary = inputs()
    debug["field_contexts"]["architecture"] = {
        "answer_with_citations": "Architecture [E1].",
        "evidence_ids": {"E1": "chunk_00003"},
        "figure_refs": [{"id": "chunk_00003", "page": "p.2"}],
        "figures": ["Full visual evidence"],
    }
    bundle = build_evidence(
        graph,
        debug,
        summary,
        figures={
            "#/pictures/0": {"caption": "Figure 1", "pages": [2]},
            "duplicate": {"duplicate_of": "#/pictures/0"},
            "uncaptioned": {},
        },
    )
    source = next(s for s in bundle.sources if s.field == "architecture")
    assert source.kind == "figure" and source.text == "Full visual evidence" and source.resolved
    row = bundle.results[0].row
    assert row["value"] == "97%" and set(row["values"]) == {"97%", "96%"}
    assert row["conflicts"] and row["dataset"] == "Test" and row["setting"] == "zero-shot"
    assert bundle.results[0].locations[0].chunk_id == "chunk_00001"
    assert "figure_omitted:duplicate" in bundle.warnings
    assert any("missing_caption" in f.warnings for f in bundle.figures)
    assert [r.id for r in bundle.results] == [r.id for r in build_evidence(graph, debug, summary).results]


def test_completed_manifest_binds_pdf_artifacts_and_figure(tmp_path):
    file, manifest = write_run(tmp_path)
    bundle = load_evidence(file, expected_run_id=manifest["run_id"], expected_paper_sha256=manifest["paper_sha256"])
    assert bundle.provenance == "run-bound"
    assert bundle.figures[0].image and bundle.figures[0].source_chunks == ["chunk_00003"]
    assert bundle.run_id in bundle.claims[0].id
    with pytest.raises(ValueError, match="Paper identity"):
        load_evidence(file, expected_paper_sha256="b" * 64)
    with pytest.raises(ValueError, match="Run identity"):
        load_evidence(file, expected_run_id="other")


@pytest.mark.parametrize(
    "key", ["pdf", "graph", "summary", "summary_debug", "figures", "tables", "parsed", "image:pic_1_#_pictures_0.png"]
)
def test_changed_artifacts_are_rejected(tmp_path, key):
    file, manifest = write_run(tmp_path)
    (tmp_path / manifest["artifacts"][key]["path"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_evidence(file)


@pytest.mark.parametrize("status", ["running", "failed"])
def test_incomplete_runs_are_rejected(tmp_path, status):
    file, _ = write_run(tmp_path, status=status)
    with pytest.raises(ValueError, match="completed run"):
        load_evidence(file)


def test_missing_artifacts_paths_and_symlinks_are_rejected(tmp_path):
    file, manifest = write_run(tmp_path)
    manifest["artifacts"].pop("graph")
    file.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="missing required"):
        load_evidence(file)
    file, manifest = write_run(tmp_path)
    manifest["artifacts"]["pdf"]["path"] = "../outside.pdf"
    file.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Unsafe"):
        load_evidence(file)
    file, _ = write_run(tmp_path)
    data = (tmp_path / "pdf").read_bytes()
    (tmp_path / "copy").write_bytes(data)
    (tmp_path / "pdf").unlink()
    (tmp_path / "pdf").symlink_to(tmp_path / "copy")
    with pytest.raises(ValueError, match="Symlink"):
        load_evidence(file)


def test_rehashed_mixed_artifacts_still_fail_identity(tmp_path):
    file, manifest = write_run(tmp_path)
    graph = json.loads((tmp_path / "graph").read_text())
    graph["stem"] = "different"
    data = json.dumps(graph).encode()
    (tmp_path / "graph").write_bytes(data)
    manifest["artifacts"]["graph"]["sha256"] = hashlib.sha256(data).hexdigest()
    file.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="paper mismatch"):
        load_evidence(file)


def test_legacy_cli_requires_opt_in_and_output_is_explicitly_unbound(tmp_path, capsys):
    file, _ = write_run(tmp_path)
    assert main([]) == 1
    assert main(["--manifest", str(file), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["provenance"] == "run-bound"
    args = [
        "--graph",
        str(tmp_path / "graph"),
        "--summary",
        str(tmp_path / "summary"),
        "--summary-debug",
        str(tmp_path / "summary_debug"),
    ]
    assert main(args) == 1
    out = tmp_path / "export/evidence.json"
    assert main(["--allow-legacy", *args, "--output", str(out)]) == 0
    assert json.loads(out.read_text())["provenance"] == "legacy-unbound"


def test_node_run_contract_loads_in_python(tmp_path):
    """Exercise the producer/consumer schema without executing any pipeline stages."""
    graph, debug, summary = inputs()
    (tmp_path / "upload").write_bytes(b"%PDF-1.7\npaper")
    script = """
const fs = require('node:fs'); const path = require('node:path');
const runs = require(process.argv[1]); const root = process.argv[2];
const run = runs.beginPaperRun(root, path.join(root, 'upload'), 'upload');
const data = JSON.parse(fs.readFileSync(0, 'utf8'));
for (const [file, value] of Object.entries(data)) {
  const target = path.join(root, file); fs.mkdirSync(path.dirname(target), {recursive:true});
  fs.writeFileSync(target, typeof value === 'string' ? value : JSON.stringify(value));
}
runs.finishPaperRun(root, run); process.stdout.write(path.join(root, run.manifest_path));
"""
    payload = {
        "scratch/v2/upload.graph.json": graph,
        "summary_debug_v2.json": debug,
        "paper_summary.md": summary,
        "scratch/v2/upload.json": {},
        "scratch/v2/upload.figures.json": {},
        "scratch/v2/upload.tables.json": {},
    }
    process = subprocess.run(
        ["node", "-e", script, str(Path("paper_run.js").resolve()), str(tmp_path)],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
    )
    bundle = load_evidence(Path(process.stdout))
    assert bundle.provenance == "run-bound" and bundle.results[0].row["value"] == "97%"


def test_two_panel_caption_is_flagged_even_for_one_extracted_asset():
    graph, debug, summary = inputs()
    caption = "Figure 2: (left) Scaled Dot-Product Attention. (right) Multi-Head Attention."
    bundle = build_evidence(
        graph, debug, summary, figures={"#/pictures/0": {"caption": caption, "type": "METHODOLOGY_FIGURE"}}
    )
    assert "caption_covers_multiple_assets" in bundle.figures[0].warnings
    assert bundle.figures[0].caption == caption
