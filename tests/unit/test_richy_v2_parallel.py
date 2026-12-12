"""
richy_v2's speed settings and concurrent vision calls: Docling's thread count, V2_VISION_WORKERS, `run_parallel`,
and table repairs / figure descriptions that run side by side yet report exactly what one-at-a-time calls reported.
"""

from __future__ import annotations

import re
import threading
import time

import pytest
from docling_core.types.doc import DocItemLabel, ImageRef
from PIL import Image

import richy_v2 as rv
from llm_client import LLMUnavailable
from tests.fixtures.docs import new_doc, prov
from tests.fixtures.fakes import StubLLM


# ─────────────────────────────────────────────
# settings
# ─────────────────────────────────────────────
def test_docling_threads_default_to_one_per_physical_core(monkeypatch):
    monkeypatch.setattr(rv.os, "cpu_count", lambda: 12)
    assert rv.docling_threads({}) == 6
    assert rv.docling_threads({"V2_DOCLING_THREADS": "3"}) == 3
    assert rv.docling_threads({"OMP_NUM_THREADS": "2"}) is None  # Docling reads it itself
    assert rv.docling_threads({"OMP_NUM_THREADS": "2", "V2_DOCLING_THREADS": "5"}) == 5
    monkeypatch.setattr(rv.os, "cpu_count", lambda: None)
    assert rv.docling_threads({}) == 4
    with pytest.raises(SystemExit, match="V2_DOCLING_THREADS must be a positive integer"):
        rv.docling_threads({"V2_DOCLING_THREADS": "0"})


def test_vision_workers_setting():
    assert rv.vision_workers({}) == rv.VISION_WORKERS_DEFAULT == 4
    assert rv.vision_workers({"V2_VISION_WORKERS": " 1 "}) == 1
    with pytest.raises(SystemExit, match="V2_VISION_WORKERS"):
        rv.vision_workers({"V2_VISION_WORKERS": "many"})


# ─────────────────────────────────────────────
# run_parallel
# ─────────────────────────────────────────────
def test_run_parallel_returns_results_in_job_order_however_they_finish():
    started = threading.Barrier(3, timeout=5)

    def job(n: int, delay: float):
        def run():
            started.wait()  # all three are in flight at once
            time.sleep(delay)
            return n

        return run

    assert rv.run_parallel([job(0, 0.05), job(1, 0.0), job(2, 0.02)], 3) == [0, 1, 2]


def test_run_parallel_with_one_worker_runs_in_order_on_this_thread():
    seen: list[tuple[int, str]] = []
    jobs = [lambda n=n: seen.append((n, threading.current_thread().name)) or n for n in range(3)]
    assert rv.run_parallel(jobs, 1) == [0, 1, 2]
    assert [n for n, _ in seen] == [0, 1, 2] and {t for _, t in seen} == {threading.current_thread().name}


def test_run_parallel_raises_a_jobs_error_after_the_others_finish():
    done: list[int] = []

    def bad():
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        rv.run_parallel([bad, lambda: done.append(1)], 2)
    assert done == [1]


# ─────────────────────────────────────────────
# tables
# ─────────────────────────────────────────────
def test_table_repairs_run_side_by_side_and_report_in_table_order(monkeypatch):
    doc = new_doc("tables")
    for i in range(3):
        doc.add_table(
            data=rv.table_data_from_paths([["Model"], ["acc"]], [[f"M{i}", "1.0"]], [""]),
            prov=prov(1, 100 + 100 * i, 180 + 100 * i),
        )
    flagged = rv.build_table_view(doc.tables[0], doc)
    flagged.quality_flags = ["corrupt_numeric_cells"]
    monkeypatch.setattr(rv, "build_table_view", lambda t, d: flagged)
    monkeypatch.setattr(rv, "_table_images", lambda t, d: [t.self_ref])
    in_flight = threading.Barrier(3, timeout=5)

    def repair(table, view, d, llm, images=None):
        in_flight.wait()  # every repair is running before any finishes
        time.sleep(0.03 * (3 - int(table.self_ref[-1])))  # the last table finishes first
        return {"ref": table.self_ref, "accepted": table.self_ref.endswith("1"), "model": "m", "images": images}

    monkeypatch.setattr(rv, "repair_table", repair)
    views, report = rv.process_tables(doc, StubLLM({}), repair=True)
    assert [r["ref"] for r in report["repairs"]] == [t.self_ref for t in doc.tables]
    assert [r["images"] for r in report["repairs"]] == [[t.self_ref] for t in doc.tables]
    assert list(views) == [t.self_ref for t in doc.tables] and views["#/tables/1"].repaired_by == "m"


# ─────────────────────────────────────────────
# figures
# ─────────────────────────────────────────────
def figures_doc(shades: list[int]):
    d = new_doc("figs")
    for n, shade in enumerate(shades):
        pic = d.add_picture(prov=prov(1, 50 + n, 400))
        pic.image = ImageRef.from_pil(Image.new("RGB", (900, 500), (shade, shade, shade)), dpi=72)
        cap = d.add_text(label=DocItemLabel.CAPTION, text=f"Figure {n + 1}: chart {n + 1}.", prov=prov(1, 401, 410))
        pic.captions.append(cap.get_ref())
    return d


def described(fail: set[str] | None = None, delay: float = 0.0):
    """A vision reply that depends only on the request: the caption it carries decides the answer."""

    def reply(prompt: str, images):
        time.sleep(delay)
        n = re.search(r"Figure (\d+):", prompt).group(1)
        if f"Figure {n}" in (fail or set()):
            return LLMUnavailable("down")
        return rv.FigureAnalysis(
            image_readable=True, figure_type="RESULT_CHART", description=f"chart {n}", data_points=[]
        )

    return reply


def run_figures(monkeypatch, shades, workers: int, **kw):
    monkeypatch.setenv("V2_VISION_WORKERS", str(workers))
    doc = figures_doc(shades)
    llm = StubLLM({"FigureAnalysis": described(**kw)})
    events: list[dict] = []
    records, stats = rv.process_figures(doc, llm, "Paper", None, events)
    texts = [p.meta.description.text if p.meta else None for p in doc.pictures]
    return records, stats, events, texts, llm


def test_figures_described_side_by_side_match_one_at_a_time(monkeypatch):
    shades = [10, 60, 10, 110]  # pictures 1 and 3 are the same image
    one = run_figures(monkeypatch, shades, 1)
    many = run_figures(monkeypatch, shades, 4, delay=0.02)
    assert many[:4] == one[:4] and one[3][0] == "[RESULT_CHART]\nchart 1"
    assert many[1]["described"] == 3 and many[1]["duplicates"] == 1 and len(many[4].calls) == 3


def test_a_copy_whose_first_image_failed_is_still_described(monkeypatch):
    shades = [10, 10, 60]
    one = run_figures(monkeypatch, shades, 1, fail={"Figure 1"})
    many = run_figures(monkeypatch, shades, 4, fail={"Figure 1"})
    assert many[:4] == one[:4]
    assert many[1]["failed"] == 1 and many[1]["described"] == 2 and many[3][1] == "[RESULT_CHART]\nchart 2"


def test_a_figure_cap_keeps_one_call_at_a_time(monkeypatch):
    monkeypatch.setenv("V2_VISION_WORKERS", "4")
    doc = figures_doc([10, 60, 110])
    llm = StubLLM({"FigureAnalysis": described(fail={"Figure 1"})})
    _, stats = rv.process_figures(doc, llm, "Paper", 1)
    # the failed first figure does not count toward the cap, so the second is described and the third is not
    assert stats["described"] == 1 and stats["failed"] == 1 and len(llm.calls) == 2
