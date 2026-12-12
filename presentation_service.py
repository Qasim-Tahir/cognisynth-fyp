"""Offline bridge for the run-bound presentation API. JSON stdout only."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from presentation_evidence import load_evidence
from presentation_plan import Profile, build_plan, save_plan
from presentation_render import export_plan


def _saved_time(folder: Path) -> str:
    if folder.is_symlink() or (folder / "manifest.json").is_symlink():
        return ""
    try:
        return str(json.loads((folder / "manifest.json").read_text()).get("created_at", ""))
    except (OSError, ValueError, TypeError):
        return ""


def saved_profile(manifest: Path, output: Path, profile: Profile) -> dict | None:
    """Read a valid historical profile without rendering or changing its provenance."""
    bundle = load_evidence(manifest)
    for folder in sorted(output.glob("*"), key=_saved_time, reverse=True):
        try:
            if folder.is_symlink() or (folder / "manifest.json").is_symlink():
                continue
            record = json.loads((folder / "manifest.json").read_text())
            if (
                record.get("version") != folder.name
                or record["run_id"] != bundle.run_id
                or record["paper_sha256"] != bundle.paper_sha256
            ):
                continue
            payloads = {}
            for name, expected in record["artifacts"].items():
                relative = Path(name)
                target = folder / relative
                if (
                    relative.is_absolute()
                    or ".." in relative.parts
                    or not target.resolve().is_relative_to(folder.resolve())
                ):
                    raise ValueError("Unsafe presentation path")
                if any((folder / Path(*relative.parts[:i])).is_symlink() for i in range(1, len(relative.parts) + 1)):
                    raise ValueError("Symlink presentation artifact")
                data = target.read_bytes()
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError("Presentation hash mismatch")
                payloads[name] = data
            if "deck.pptx" not in payloads:
                continue
            plan = json.loads(payloads["plan.json"])["plan"]
            report = json.loads(payloads["validation.json"])
            evidence = json.loads(payloads["evidence.json"])
            if (
                plan["profile"] != profile
                or not report["valid"]
                or plan.get("run_id") != bundle.run_id
                or plan.get("paper_sha256") != bundle.paper_sha256
                or evidence.get("run_id") != bundle.run_id
                or evidence.get("paper_sha256") != bundle.paper_sha256
            ):
                continue
            from presentation_plan import DeckPlan

            return {
                "version": folder.name,
                "plan": plan,
                "report": report,
                "review": _review_notes(DeckPlan.model_validate(plan), report),
                "recovered": bool(bundle.manifest and "import_receipt" in bundle.manifest.artifacts),
                "sources": evidence["sources"],
                "producing_code": record,
                "reused": True,
            }
        except (OSError, ValueError, KeyError):
            continue
    return None


def _review_notes(plan, report: dict) -> list[dict]:
    """Group actionable issues on selected slides; leave audit diagnostics in saved files."""
    numbers = {slide.id: i for i, slide in enumerate(plan.slides, 1)}
    groups: dict[str, set[int]] = {}
    for issue in report["warnings"]:
        if issue.get("slide_id") not in numbers:
            continue
        code, message = issue["code"], issue["message"]
        category = None
        if code in ("source_discrepancy", "measurement_unit"):
            category = "numbers"
        elif code == "unavailable_image":
            category = "figures"
        elif code == "evidence_warning":
            if any(term in message for term in ("unverified", "conflict", "multiple_values")):
                category = "numbers"
            elif any(term in message for term in ("unresolved", "without_local_citation")):
                category = "sources"
        if category:
            groups.setdefault(category, set()).add(numbers[issue["slide_id"]])
    descriptions = {
        "numbers": (
            "Check reported numbers",
            "Some selected claims or result labels carry saved uncertainty flags. "
            "Check their source passages before presenting.",
        ),
        "sources": (
            "Check source support",
            "Some selected statements have incomplete citation mappings. Review the saved source context.",
        ),
        "figures": (
            "Check figures",
            "An original image could not be rendered. Check the affected slide before using the deck.",
        ),
    }
    notes = [
        {"code": code, "title": descriptions[code][0], "message": descriptions[code][1], "slides": sorted(slides)}
        for code, slides in groups.items()
    ]
    if any(w.startswith("profile_constraint_unmet") for w in plan.warnings):
        notes.append(
            {
                "code": "length",
                "title": "Limited saved evidence",
                "message": "There was not enough suitable saved content to fill the selected length "
                "without adding filler.",
                "slides": [],
            }
        )
    if any(w.startswith("omitted_unverified_claim:") for w in plan.warnings):
        notes.append(
            {
                "code": "omissions",
                "title": "Uncertain claims excluded",
                "message": "Saved claims marked unverified were left out of the presentation. "
                "Their original text remains in the saved evidence.",
                "slides": [],
            }
        )
    return notes


def generate(manifest: Path, output: Path, profile: Profile) -> dict:
    bundle = load_evidence(manifest)
    plan = build_plan(bundle, profile)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".plan-", dir=output) as private:
        saved = Path(private) / "plan.json"
        save_plan(saved, plan, bundle, artifact_root=manifest.parent)
        version = export_plan(saved, output)
    report = json.loads((version / "validation.json").read_text())
    return {
        "version": version.name,
        "plan": plan.model_dump(mode="json"),
        "report": report,
        "review": _review_notes(plan, report),
        "recovered": bool(bundle.manifest and "import_receipt" in bundle.manifest.artifacts),
        "sources": [s.model_dump(mode="json") for s in bundle.sources],
        "qa": {"status": "not_requested", "limitation": "Rendered previews require the optional development QA tool."},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--profile", choices=["short", "standard"], required=True)
    parser.add_argument("--reuse", action="store_true", help="Return an existing valid profile before rendering")
    args = parser.parse_args(argv)
    result = saved_profile(args.manifest, args.output_root, args.profile) if args.reuse else None
    print(json.dumps(result or generate(args.manifest, args.output_root, args.profile), ensure_ascii=False))


if __name__ == "__main__":
    main()
