"""Persist optional visual previews alongside an immutable saved presentation."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path

from scripts.presentation_qa import render_qa


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _safe(folder: Path, name: str) -> Path:
    if not re.fullmatch(r"deck\.pdf|slide-\d+\.png", name):
        raise ValueError("Invalid preview asset")
    target = folder / name
    if target.is_symlink() or not target.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Unsafe preview asset")
    return target


def _validate_ready(record: dict) -> None:
    pages = record.get("pages")
    if not isinstance(pages, list) or not pages:
        raise ValueError("Preview pages are incomplete")
    for index, name in enumerate(pages, 1):
        match = re.fullmatch(r"slide-(\d+)\.png", name) if isinstance(name, str) else None
        if not match or int(match[1]) != index:
            raise ValueError("Preview pages are not in slide order")
    if set(record.get("artifacts", {})) != {"deck.pdf", *pages}:
        raise ValueError("Preview artifacts are incomplete")


def create_preview(deck: Path, output: Path, run_id: str, version: str, *, renderer=render_qa) -> dict:
    """Reuse hash-checked preview bytes or render a separate cache without changing the deck."""
    if deck.is_symlink() or output.is_symlink():
        raise ValueError("Symlink preview paths are unavailable")
    deck_hash = _hash(deck)
    expected = {"schema_version": 1, "run_id": run_id, "version": version, "deck_sha256": deck_hash}
    record_path = output / "preview.json"
    if record_path.is_symlink():
        raise ValueError("Symlink preview metadata is unavailable")
    if record_path.exists():
        record = json.loads(record_path.read_text())
        if any(record.get(k) != v for k, v in expected.items()):
            raise ValueError("Preview no longer matches its saved presentation")
        for name, digest in record.get("artifacts", {}).items():
            if _hash(_safe(output, name)) != digest:
                raise ValueError("Preview failed artifact validation")
        if record.get("status") == "ready":
            _validate_ready(record)
            return record
    with tempfile.TemporaryDirectory(prefix=".preview-", dir=deck.parent) as private:
        staging = Path(private)
        report = renderer(deck, staging, timeout=30)
        if _hash(deck) != deck_hash:
            raise ValueError("Presentation changed during preview rendering")
        pages = report.get("previews", [])
        ready = report.get("status") == "passed" and bool(pages)
        record = {
            **expected,
            "status": "ready" if ready else "unavailable",
            "pages": pages if ready else [],
            "artifacts": {},
            "message": ""
            if ready
            else "Preview rendering is unavailable. Download the PPTX to view this saved presentation.",
        }
        if ready:
            for name in [*pages, "deck.pdf"]:
                record["artifacts"][name] = _hash(_safe(staging, name))
            _validate_ready(record)
        (staging / "preview.json").write_text(json.dumps(record, indent=2))
        output.mkdir(exist_ok=True)
        for name in [*record["artifacts"], "preview.json"]:
            if name != "preview.json":
                _safe(output, name)
            (staging / name).replace(output / name)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deck", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(create_preview(args.deck, args.output, args.run_id, args.version)))


if __name__ == "__main__":
    main()
