"""Optional isolated LibreOffice/Poppler QA. Saved plans/decks are never modified."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

_log = logging.getLogger("presentation_qa")


def inspect_geometry(deck: Path) -> list[dict]:
    from pptx import Presentation

    prs = Presentation(str(deck))
    issues = []
    for number, slide in enumerate(prs.slides, 1):
        for shape in slide.shapes:
            if (
                shape.left < 0
                or shape.top < 0
                or shape.left + shape.width > (prs.slide_width or 0) + 100
                or shape.top + shape.height > (prs.slide_height or 0) + 100
            ):
                issues.append({"slide": number, "shape": shape.shape_id, "code": "outside_slide"})
    return issues


def render_qa(deck: Path, output: Path, *, timeout: int = 45, runner: Callable = subprocess.run) -> dict:
    """Use unique office profiles, bounded subprocesses, lossless report of unavailable QA."""
    from pptx import Presentation

    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    expected = len(Presentation(str(deck)).slides)
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "unavailable",
        "expected_pages": expected,
        "rendered_pages": 0,
        "geometry_issues": inspect_geometry(deck),
        "previews": [],
        "versions": {},
        "font_matches": {},
        "warnings": [],
        "human_review": "pending",
        "powerpoint_release_check": "pending",
        "limitation": "Geometry and conversion checks do not certify readability or identical PowerPoint rendering.",
    }
    try:
        for name in ("libreoffice", "pdftoppm", "pdftotext", "fc-match"):
            if not shutil.which(name):
                raise ValueError(f"{name} is unavailable")
        for name, args in [("libreoffice", ["--version"]), ("pdftoppm", ["-v"])]:
            result = runner([name, *args], capture_output=True, text=True, timeout=timeout, check=True)
            report["versions"][name] = (result.stdout + result.stderr).strip()
        for font in ("Arial", "Liberation Sans"):
            result = runner(
                ["fc-match", "--format", "%{family}|%{file}|%{fontversion}\n", font],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=True,
            )
            match = result.stdout.strip()
            font_file = Path(match.split("|")[1]) if "|" in match else None
            report["font_matches"][font] = {
                "match": match,
                "sha256": hashlib.sha256(font_file.read_bytes()).hexdigest()
                if font_file and font_file.is_file()
                else None,
            }
            if font.casefold() not in result.stdout.split("|")[0].casefold():
                report["warnings"].append(f"font_substitution:{font}:{result.stdout.strip()}")
        with tempfile.TemporaryDirectory(prefix="cognisynth-office-") as isolated:
            private = Path(isolated)
            source = private / "deck.pptx"
            shutil.copyfile(deck, source)
            runner(
                [
                    "libreoffice",
                    "-env:UserInstallation=" + (private / "profile").as_uri(),
                    "--headless",
                    "--convert-to",
                    "pdf",
                    "--outdir",
                    str(private),
                    str(source),
                ],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=True,
            )
            pdf = private / "deck.pdf"
            if not pdf.is_file() or pdf.stat().st_size < 100:
                raise ValueError("Office conversion produced no PDF")
            runner(
                ["pdftoppm", "-png", "-scale-to", "1400", str(pdf), str(private / "slide")],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=True,
            )
            runner(
                ["pdftotext", "-layout", str(pdf), str(private / "deck.txt")],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=True,
            )
            pages = sorted(private.glob("slide-*.png"))
            from PIL import Image, ImageChops

            blank = []
            for i, page in enumerate(pages, 1):
                with Image.open(page) as im:
                    if ImageChops.difference(im.convert("RGB"), Image.new("RGB", im.size, "white")).getbbox() is None:
                        blank.append(i)
                shutil.copyfile(page, output / page.name)
            shutil.copyfile(pdf, output / "deck.pdf")
            shutil.copyfile(private / "deck.txt", output / "deck.txt")
            report["previews"] = [p.name for p in pages]
            report["rendered_pages"] = len(pages)
            report["blank_pages"] = blank
            report["status"] = (
                "passed" if len(pages) == expected and not blank and not report["geometry_issues"] else "failed"
            )
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        report["warnings"].append(f"{type(exc).__name__}: {exc}")
    report["seconds"] = time.perf_counter() - started
    (output / "qa.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deck", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=45)
    args = parser.parse_args(argv)
    report = render_qa(args.deck, args.output, timeout=args.timeout)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
