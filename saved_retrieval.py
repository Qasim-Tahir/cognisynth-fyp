"""Archive existing chunk vectors and restore a validated run in one Neo4j transaction.

No model loading, embedding, research stages or LLM calls occur here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

MODEL = "BAAI/bge-m3"
DIMENSIONS = 1024
PREPROCESSING = "title | section_path joined by > + newline + text; normalized; v1"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save_retrieval(destination: Path, graph_path: Path, vectors: list[list[float]]) -> None:
    """Persist vectors produced by this graph build with exact input and order identity."""
    data = graph_path.read_bytes()
    graph = json.loads(data)
    payload = {
        "schema_version": 1,
        "model": MODEL,
        "dimensions": DIMENSIONS,
        "preprocessing": PREPROCESSING,
        "graph_sha256": _sha(data),
        "chunk_ids": [c["id"] for c in graph["chunks"]],
        "vectors": vectors,
    }
    validate_retrieval(graph, data, payload)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    temporary.replace(destination)


def validate_retrieval(graph: dict, graph_bytes: bytes, payload: dict) -> list[list[float]]:
    """Reject incompatible or incomplete snapshots before any database mutation."""
    from kg_v2 import RELATION_TYPES

    if (
        payload.get("schema_version") != 1
        or payload.get("model") != MODEL
        or payload.get("dimensions") != DIMENSIONS
        or payload.get("preprocessing") != PREPROCESSING
        or payload.get("graph_sha256") != _sha(graph_bytes)
    ):
        raise ValueError("Saved retrieval metadata is missing or incompatible")
    ids = [c["id"] for c in graph["chunks"]]
    vectors = payload.get("vectors", [])
    if not ids or len(set(ids)) != len(ids) or ids != payload.get("chunk_ids") or len(vectors) != len(ids):
        raise ValueError("Saved chunk ordering or vector count does not match the graph")
    for vector in vectors:
        if (
            not isinstance(vector, list)
            or len(vector) != DIMENSIONS
            or any(
                isinstance(v, bool) or not isinstance(v, (float, int)) or not float("-inf") < v < float("inf")
                for v in vector
            )
            or not any(vector)
        ):
            raise ValueError("Invalid saved embedding vector")
    entities = {e["name"] for e in graph.get("entities", {}).values()}
    if any(
        r.get("type") not in RELATION_TYPES or r.get("src") not in entities or r.get("tgt") not in entities
        for r in graph.get("relations", [])
    ):
        raise ValueError("Invalid archived graph relation")
    return vectors


def restore_run(driver, manifest_path: Path, expected_run_id: str, expected_paper_sha256: str) -> None:
    """Preflight a sealed archive, then replace the active graph atomically."""
    from doc_utils import SectionInfo
    from kg_v2 import Chunk, ensure_schema, ingest
    from presentation_evidence import load_evidence

    bundle = load_evidence(manifest_path, expected_run_id=expected_run_id, expected_paper_sha256=expected_paper_sha256)
    manifest = bundle.manifest
    if manifest is None or "retrieval" not in manifest.artifacts:
        raise ValueError("Chat unavailable: this run has no saved retrieval state")
    base = manifest_path.parent
    graph_bytes = (base / manifest.artifacts["graph"].path).read_bytes()
    graph = json.loads(graph_bytes)
    payload = json.loads((base / manifest.artifacts["retrieval"].path).read_bytes())
    vectors = validate_retrieval(graph, graph_bytes, payload)
    chunks = [Chunk(**c) for c in graph["chunks"]]
    sections = [SectionInfo(**s) for s in graph["sections"]]

    def replace(tx):
        ingest(
            driver,
            graph["title"],
            manifest.stem,
            sections,
            chunks,
            graph["entities"],
            graph["relations"],
            graph.get("mentions", []),
            vectors,
            clear=True,
            transaction=tx,
        )
        tx.run(
            "MATCH (p:Paper {stem: $stem}) SET p.run_id = $run, p.paper_sha256 = $sha",
            stem=manifest.stem,
            run=expected_run_id,
            sha=expected_paper_sha256,
        ).consume()

    with driver.session() as session:
        ensure_schema(session)
        session.execute_write(replace)
        session.run("CALL db.awaitIndexes(60)").consume()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--paper-sha256", required=True)
    args = parser.parse_args()
    from neo4j import GraphDatabase

    from settings import neo4j_settings

    settings = neo4j_settings()
    with GraphDatabase.driver(settings.uri, auth=(settings.user, settings.password)) as driver:
        restore_run(driver, args.manifest, args.run_id, args.paper_sha256)
    print(json.dumps({"run_id": args.run_id, "paper_sha256": args.paper_sha256, "chat_ready": True}))


if __name__ == "__main__":
    main()
