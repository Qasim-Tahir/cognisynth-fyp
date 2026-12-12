import json
import shutil

from presentation_plan import build_plan
from presentation_service import _review_notes, generate
from tests.unit.test_presentation_evidence import write_run
from tests.unit.test_presentation_plan import rich_bundle


def test_bridge_creates_downloadable_run_bound_package_with_matching_identity(tmp_path):
    manifest, identity = write_run(tmp_path)
    result = generate(manifest, tmp_path / "presentations", "short")
    folder = tmp_path / "presentations" / result["version"]
    assert result["plan"]["run_id"] == identity["run_id"]
    assert result["plan"]["paper_sha256"] == identity["paper_sha256"]
    assert result["report"]["rendered_appendix_rows"] == 0
    assert result["report"]["appendix_slides"] == 0
    assert result["report"]["notes_style"] == "presenter-v2"
    assert len(result["plan"]["slides"]) <= 8
    assert result["sources"]
    assert (folder / "deck.pptx").exists()
    assert json.loads((folder / "manifest.json").read_text())["run_id"] == identity["run_id"]


def test_review_groups_only_actionable_selected_content_not_each_diagnostic():
    plan = build_plan(rich_bundle())
    slide = plan.slides[1]
    report = {
        "warnings": [
            {"code": "upstream_value_unverified", "message": f"Generic limitation for row {i}", "slide_id": slide.id}
            for i in range(300)
        ]
    }
    report["warnings"].extend(
        [
            {"code": "evidence_warning", "message": f"claim:id-{i}:unverified_numbers", "slide_id": slide.id}
            for i in range(40)
        ]
    )
    report["warnings"].append(
        {"code": "evidence_warning", "message": "conflicting_values", "slide_id": "unselected-archive-slide"}
    )
    review = _review_notes(plan, report)
    assert {note["code"] for note in review} == {"numbers", "omissions"}
    numbers = next(note for note in review if note["code"] == "numbers")
    assert numbers["slides"] == [2]
    assert "id-" not in numbers["message"]


def test_saved_profile_reuses_original_bytes_without_rendering_and_rejects_tampering(tmp_path, monkeypatch):
    from presentation_service import saved_profile

    manifest, identity = write_run(tmp_path)
    output = tmp_path / "presentations"
    generated = generate(manifest, output, "short")
    deck = output / generated["version"] / "deck.pptx"
    before = deck.read_bytes()
    monkeypatch.setattr(
        "presentation_service.export_plan", lambda *a: (_ for _ in ()).throw(AssertionError("rendered cache hit"))
    )
    result = saved_profile(manifest, output, "short")
    assert result["version"] == generated["version"] and result["reused"]
    assert result["plan"]["run_id"] == identity["run_id"]
    assert deck.read_bytes() == before
    assert saved_profile(manifest, output, "standard") is None
    deck.write_bytes(b"changed")
    assert saved_profile(manifest, output, "short") is None


def test_saved_profile_uses_creation_time_instead_of_content_hash_order(tmp_path):
    from presentation_service import saved_profile

    manifest, _ = write_run(tmp_path)
    output = tmp_path / "presentations"
    generated = generate(manifest, output, "short")
    original = output / generated["version"]
    old = output / ("f" * 16 + "-20260101T000000Z-12345678")
    new = output / ("0" * 16 + "-20260201T000000Z-12345678")
    original.rename(old)
    shutil.copytree(old, new)
    for folder, timestamp in ((old, "2026-01-01T00:00:00+00:00"), (new, "2026-02-01T00:00:00+00:00")):
        record_path = folder / "manifest.json"
        record = json.loads(record_path.read_text())
        record.update(version=folder.name, created_at=timestamp)
        record_path.write_text(json.dumps(record))
    assert saved_profile(manifest, output, "short")["version"] == new.name


def test_omitted_uncertain_claims_have_one_readable_review_note():
    plan = build_plan(rich_bundle())
    plan.warnings.extend(["omitted_unverified_claim:private-claim-a", "omitted_unverified_claim:private-claim-b"])
    review = _review_notes(plan, {"warnings": []})
    omissions = [note for note in review if note["code"] == "omissions"]
    assert len(omissions) == 1
    assert "left out" in omissions[0]["message"]
    assert "private-claim" not in str(omissions)


def test_saved_profile_rejects_self_consistent_files_bound_to_another_paper(tmp_path):
    import hashlib

    from presentation_service import saved_profile

    manifest, _ = write_run(tmp_path)
    output = tmp_path / "presentations"
    result = generate(manifest, output, "short")
    folder = output / result["version"]
    for name in ("plan.json", "evidence.json"):
        original = (folder / name).read_bytes()
        record_path = folder / "manifest.json"
        original_record = record_path.read_bytes()
        data = json.loads(original)
        identity = data["plan"] if name == "plan.json" else data
        identity["paper_sha256"] = "f" * 64
        changed = json.dumps(data).encode()
        (folder / name).write_bytes(changed)
        record = json.loads(original_record)
        record["artifacts"][name] = hashlib.sha256(changed).hexdigest()
        record_path.write_text(json.dumps(record))
        assert saved_profile(manifest, output, "short") is None
        (folder / name).write_bytes(original)
        record_path.write_bytes(original_record)
