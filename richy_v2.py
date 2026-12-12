"""
richy_v2.py — Stage 1 v2: PDF parsing + multimodal enrichment.

v1 (richy.py) is untouched; this file is a side-by-side alternative.
See decisions.md §2 for the full rationale. Summary of what changed:

  Tables   * multi-page fragments merged into one table (repeated headers dropped)
           * multi-level ("nested") column headers kept as header *paths*
             (e.g. "OmniDocBench / English / Text") instead of docling's single
             flattened header row
           * group rows ("Pipeline models") become a row attribute, not data
           * table-of-contents "tables" removed
           * structural sanity checks; suspicious tables are re-transcribed by a
             VLM from the table image and the repair is accepted ONLY if its
             numbers agree with the PDF text layer (≥90%)
  Figures  * one structured VLM call per figure (type + description + printed
             data points) instead of classify-then-describe (2 calls)
           * context = caption + paragraphs that *mention* "Figure N" + nearby text
           * image-hash dedup across the whole document (v1 reset per batch)
  Formulas * batched LaTeX transcription (several formula crops per request)
  Infra    * provider-agnostic LLM client with fallback (llm_client.py) —
             Llama 4 Scout is gone from Groq
           * post-conversion enrichment (no subclassing of docling internals)
           * outputs in scratch/v2/ so v1 and v2 can be compared side by side

Usage
    python richy_v2.py data/paper.pdf
    python richy_v2.py data/paper.pdf --server-compat      # also write the files server.js reads
    python richy_v2.py data/paper.pdf --no-formulas --max-figures 10
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel

from docling_core.types.doc import (
    BoundingBox,
    CoordOrigin,
    DescriptionMetaField,
    DocItem,
    DocItemLabel,
    DoclingDocument,
    FormulaItem,
    ImageRef,
    PictureItem,
    PictureMeta,
    TableItem,
    TextItem,
)

from doc_utils import (
    build_section_index,
    build_table_view,
    attach_orphan_captions,
    caption_of,
    caption_refs,
    detect_title,
    merge_multipage_tables,
    normalise_repaired_cell,
    number_agreement,
    numeric_tokens,
    remove_toc_tables,
    render_markdown,
    render_table_markdown,
    restore_spanned_copies,
    split_glued_captions,
    stacks_numbers,
    table_data_from_paths,
    validate_table_repair,
)
from llm_client import LLM, LLMResult, LLMUnavailable, png_bytes
import parse_cache
import progress
from doc_utils import sanitize

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
_log = logging.getLogger("richy_v2")

OUT_DIR_DEFAULT = Path("scratch/v2")
VisionLLM = LLM | parse_cache.CachedLLM     # enrichment calls go through the VLM cache in main()
FIGURE_TYPES = ("RESULT_CHART", "ARCHITECTURE_DIAGRAM", "EXAMPLE_OUTPUT",
                "METHODOLOGY_FIGURE", "DATASET_SAMPLE", "OTHER")


# ─────────────────────────────────────────────
# STRUCTURED OUTPUT SCHEMAS
# ─────────────────────────────────────────────
class DataPoint(BaseModel):
    entity: str      # model / system / series the value belongs to
    metric: str
    dataset: str     # "" if not visible
    value: str       # exactly as printed


class FigureAnalysis(BaseModel):
    image_readable: bool
    figure_type: Literal["RESULT_CHART", "ARCHITECTURE_DIAGRAM", "EXAMPLE_OUTPUT",
                         "METHODOLOGY_FIGURE", "DATASET_SAMPLE", "OTHER"]
    description: str
    data_points: list[DataPoint]


class HeaderPath(BaseModel):
    path: list[str]


class RepairedRow(BaseModel):
    group: str
    cells: list[str]


class RepairedTable(BaseModel):
    readable: bool
    columns: list[HeaderPath]
    rows: list[RepairedRow]


class FormulaLatex(BaseModel):
    index: int
    latex: str


class FormulaBatch(BaseModel):
    formulas: list[FormulaLatex]


# ─────────────────────────────────────────────
# PROMPTS
# ─────────────────────────────────────────────
FIGURE_SYSTEM = (
    "You analyse figures from machine-learning research papers. You only report what "
    "is visible in the image or stated in the provided paper context. Never guess numbers."
)

FIGURE_PROMPT = """Paper: {title}
{context}
Step 1 — choose figure_type (apply the rules in order):
 1. Only a logo, publisher mark, watermark or decorative image → OTHER
 2. Labeled boxes/modules connected by arrows describing how a system is built → ARCHITECTURE_DIAGRAM
 3. A real input being processed into an output, qualitative examples, demos, capability showcases → EXAMPLE_OUTPUT
 4. A chart/table from a different domain than this paper (it is being parsed/shown as an example) → EXAMPLE_OUTPUT
 5. Training procedure, data pipeline, algorithm steps as a process → METHODOLOGY_FIGURE
 6. Example data items, annotation samples, dataset statistics → DATASET_SAMPLE
 7. Plots/bars/tables of THIS paper's quantitative results → RESULT_CHART

Step 2 — description: ONE dense paragraph (max 250 words; 120 for OTHER), no lists, no headings.
 * RESULT_CHART: name every system compared, the metric(s) and dataset(s), who wins and by how much,
   then one sentence on what this supports in the paper.
 * ARCHITECTURE_DIAGRAM: name all components and the data flow from input to output, and what is novel.
 * EXAMPLE_OUTPUT: the capability shown, the input, the output, and how well it appears to work.
 * METHODOLOGY_FIGURE: the process, its stages, and the problem it solves.
 * DATASET_SAMPLE: the dataset, data type and visible statistics.

Step 3 — data_points: every number PRINTED in the figure (axis tick labels excluded) that is a
measured result, as {{entity, metric, dataset, value}}. value must be copied exactly as printed.
Use "" for an unknown dataset. Return [] if no result numbers are printed.

Set image_readable=false only if you cannot see the image content at all."""

TABLE_SYSTEM = (
    "You transcribe tables from research-paper images into structured JSON. You copy cell text "
    "exactly as printed — never compute, round, reorder digits or invent values."
)

TABLE_PROMPT = """Transcribe the table in the image(s){multi}.
Caption: {caption}

An automatic parser produced the version below, which has these problems: {flags}.
Use it only as a hint for spelling; the IMAGE is the source of truth for structure.
{draft}

Output rules:
- columns: one entry per leaf column, left to right. `path` lists that column's header cells from the
  TOP header row down to the bottom one. A spanning header (e.g. "English" over three columns) is
  repeated in the path of every column it covers. The row-label column gets a path like ["Model"].
- rows: one entry per data row, top to bottom; `cells` has exactly one string per column.
  A row that is just a label spanning the full width (e.g. "Pipeline models") is NOT a row:
  put that label in `group` of the rows that follow it. Otherwise group = "".
- The draft's own headers may be merged too (e.g. "table order" can really be two columns "table" and
  "order"): count the leaf columns in the IMAGE. Every number printed in the table must appear in
  your output — never drop values.
- A value printed once but centred under several columns (one cost for both language pairs) belongs to
  each column it covers: repeat it in every one of those cells, never pick one of them.
- If one printed cell holds two values that belong to two different columns, split them.
- Empty cells are "". Keep symbols such as %, ×, ↑, ↓, ± and citation markers like [12].
- readable=false if the image does not show a legible table."""

FORMULA_PROMPT = """Transcribe each of the {n} formula image(s) into LaTeX.
Image i corresponds to index i (0-based, in the order given).
Return clean LaTeX without surrounding $ or \\[ \\] delimiters. Return "" for an image that is not a formula."""

# 3-tier hallucination handling (kept from v1, applied to the structured description)
SOFT_HALLUCINATION_MARKERS = (
    "does not match the context", "not directly shown", "image provided does not",
    "does not appear to be related", "based on the context provided",
    "based on the provided context", "cannot see the image", "i can't see",
)
STRIP_PATTERNS = (
    r"(?m)^The final answer is:.*$", r"\$\\boxed\{.*?\}\$",
    r"(?m)^## Step \d+:.*$", r"(?m)^## \d+:.*$",
)


# ─────────────────────────────────────────────
# DOCLING CONVERSION
# ─────────────────────────────────────────────
# OCR reads text Docling cannot take from the PDF itself: scanned pages, bitmap tables, and text inside
# pictures. On a born-digital PDF the last is all it adds (noise like "3×3=" from example images, which
# the VLM describes anyway), at about 1.4-1.9× the conversion time (FYP-46, docs/design/ocr.md).
# RICHY_OCR: auto (default) = OCR when some page has no text layer, or when a table came back without
# text (convert_document); on = always; off = never.
OCR_ENV = "RICHY_OCR"
OCR_MODES = ("auto", "on", "off")
MIN_PAGE_CHARS = 20          # a page with fewer extractable characters counts as scanned


def ocr_mode(env: dict | None = None) -> str:
    raw = ((os.environ if env is None else env).get(OCR_ENV) or "auto").strip().lower()
    if raw not in OCR_MODES:
        raise SystemExit(f"❌ {OCR_ENV} must be one of {', '.join(OCR_MODES)}, got {raw!r}")
    return raw


# V2_DOCLING_THREADS: Docling's torch threads (layout and table models). Default: one per physical core (half the
# logical CPUs); on the 6-core / 12-thread laptop 6 made a 15-page conversion 1.3x faster than Docling's own 4, and
# 12 would be slower. With OMP_NUM_THREADS set and no V2_DOCLING_THREADS, Docling reads OMP_NUM_THREADS itself.
DOCLING_THREADS_ENV = "V2_DOCLING_THREADS"
# V2_VISION_WORKERS: vision calls (table repairs, figure descriptions) in flight at once. A call takes ~10-20 s, so
# one at a time reached ~4 requests a minute against the model's 12; llm_client's limiter still paces every request.
VISION_WORKERS_ENV = "V2_VISION_WORKERS"
VISION_WORKERS_DEFAULT = 4


def _positive_int(env: Mapping[str, str], name: str) -> int | None:
    raw = (env.get(name) or "").strip()
    if not raw:
        return None
    if not raw.isdigit() or int(raw) < 1:
        raise SystemExit(f"❌ {name} must be a positive integer, got {raw!r}")
    return int(raw)


def docling_threads(env: Mapping[str, str] | None = None) -> int | None:
    values = os.environ if env is None else env
    explicit = _positive_int(values, DOCLING_THREADS_ENV)
    if explicit is not None or (values.get("OMP_NUM_THREADS") or "").strip():
        return explicit
    return max(1, (os.cpu_count() or 8) // 2)


def vision_workers(env: Mapping[str, str] | None = None) -> int:
    return _positive_int(os.environ if env is None else env, VISION_WORKERS_ENV) or VISION_WORKERS_DEFAULT


def pages_without_text(pdf_path: Path, min_chars: int = MIN_PAGE_CHARS) -> list[int]:
    """1-based numbers of the pages whose text layer has fewer than `min_chars` characters."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        missing = []
        for i in range(len(pdf)):
            page = pdf[i]
            textpage = page.get_textpage()
            if textpage.count_chars() < min_chars:
                missing.append(i + 1)
            textpage.close()
            page.close()
        return missing
    finally:
        pdf.close()


# Docling's picture box can end inside the figure (a chart lost its x-axis title). The PDF knows where the
# placed image or drawing really ends, so a box is widened to an object it almost fills.
PICTURE_MIN_COVER = 0.8  # share of Docling's box that must lie inside the PDF object
PICTURE_MAX_GROWTH = 1.5  # a much larger result means a page background or an image holding several figures

Box = tuple[float, float, float, float]  # left, bottom, right, top in points, from the page's bottom left


def widened_box(box: Box, objects: list[Box], captions: list[Box] | None = None) -> Box:
    """`box` grown to the PDF objects that hold most of it, short of any caption above or below, or unchanged."""
    def area(b: Box) -> float:
        return max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0)

    out = box
    for o in objects:
        inside = (max(box[0], o[0]), max(box[1], o[1]), min(box[2], o[2]), min(box[3], o[3]))
        if area(box) and area(inside) >= PICTURE_MIN_COVER * area(box):
            out = (min(out[0], o[0]), min(out[1], o[1]), max(out[2], o[2]), max(out[3], o[3]))
    for c in captions or []:  # a placed drawing's margin can reach into the caption's line
        if c[2] <= out[0] or c[0] >= out[2]:
            continue
        left, bottom, right, top = out
        if c[1] + c[3] < box[1] + box[3]:
            out = (left, max(bottom, min(c[3], box[1])), right, top)
        else:
            out = (left, bottom, right, min(top, max(c[1], box[3])))
    return out if area(out) <= PICTURE_MAX_GROWTH * area(box) else box


def pdf_figure_boxes(pdf_path: Path) -> Callable[[int], list[Box]]:
    """page number -> boxes of the images and drawings placed on that page ([] on a rotated page)."""
    import pypdfium2 as pdfium
    from pypdfium2 import raw

    def boxes(page_no: int) -> list[Box]:
        pdf = pdfium.PdfDocument(str(pdf_path))
        try:
            page = pdf[page_no - 1]
            if page.get_rotation():
                return []
            x, y = page.get_cropbox()[:2]
            found = page.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE, raw.FPDF_PAGEOBJ_FORM], max_depth=1)
            return [(o[0] - x, o[1] - y, o[2] - x, o[3] - y) for o in (obj.get_bounds() for obj in found)]
        finally:
            pdf.close()

    return boxes


def _caption_boxes(doc: DoclingDocument, page_no: int) -> list[Box]:
    height = doc.pages[page_no].size.height
    found = []
    for item in doc.texts:
        if item.label == DocItemLabel.CAPTION or re.match(r"\s*(?:Figure|Fig\.|Table)\s*\d+\s*[:.|]", item.text):
            for p in item.prov:
                if p.page_no == page_no:
                    b = p.bbox.to_bottom_left_origin(height)
                    found.append((b.l, b.b, b.r, b.t))
    return found


def widen_pictures(doc: DoclingDocument, objects: Callable[[int], list[Box]]) -> list[dict]:
    """Widen every picture box that ends inside its figure and crop it again from the page image.
    Returns one {ref, page, from, to} per picture changed."""
    changed = []
    for pic in doc.pictures:
        if not pic.prov:
            continue
        page_no = pic.prov[0].page_no
        old = pic.prov[0].bbox
        b = old.to_bottom_left_origin(doc.pages[page_no].size.height)
        box = (b.l, b.b, b.r, b.t)
        new = widened_box(box, objects(page_no), _caption_boxes(doc, page_no))
        if max(abs(n - o) for n, o in zip(new, box, strict=True)) < 1.0:
            continue
        pic.prov[0].bbox = BoundingBox(l=new[0], b=new[1], r=new[2], t=new[3], coord_origin=CoordOrigin.BOTTOMLEFT)
        image = DocItem.get_image(pic, doc)  # FloatingItem.get_image would return the old stored crop
        if image is None:
            pic.prov[0].bbox = old
            continue
        scale = image.width / (new[2] - new[0])
        pic.image = ImageRef.from_pil(image, dpi=round(72 * scale))
        changed.append({"ref": pic.self_ref, "page": page_no, "from": [round(v, 1) for v in box],
                        "to": [round(v, 1) for v in new]})
    return changed


def tables_without_text(doc: DoclingDocument) -> list[str]:
    """Refs of the tables none of whose cells hold text. With OCR off, a table that is an image in the
    PDF (a scanned page, or a pasted bitmap on an otherwise born-digital page) comes back like this:
    the FYP-46 image-table benchmark lost 4 of 4 tables, while born-digital parses never have one."""
    return [t.self_ref for t in doc.tables if not any((c.text or "").strip() for c in t.data.table_cells)]


def decide_ocr(pdf_path: Path, mode: str) -> dict:
    """{"mode", "enabled", "reason"}: whether Docling runs OCR on this PDF, and why."""
    if mode != "auto":
        return {"mode": mode, "enabled": mode == "on", "reason": f"{OCR_ENV}={mode}"}
    try:
        missing = pages_without_text(pdf_path)
    except Exception as e:                       # unreadable by pdfium: let Docling OCR it
        return {"mode": mode, "enabled": True, "reason": f"text layer not checked ({str(e)[:80]})"}
    if missing:
        return {"mode": mode, "enabled": True,
                "reason": f"{len(missing)} page(s) without a text layer, e.g. {missing[:5]}"}
    return {"mode": mode, "enabled": False, "reason": "every page has a text layer"}


# Everything that changes Docling's output goes here: convert_pdf builds its options from it and the
# conversion cache key (parse_cache.conversion_key) hashes it, so a change here invalidates the cache.
DOCLING_OPTIONS = {
    "images_scale": 3.0,                # crisp crops for the VLM (same as v1)
    "generate_picture_images": True,
    "generate_table_images": True,      # needed for VLM table repair
    "generate_page_images": True,       # needed to crop formulas post-conversion
    "do_table_structure": True,
    "table_mode": "accurate",
    "do_cell_matching": True,
}


def conversion_options(ocr: bool) -> dict:
    return {**DOCLING_OPTIONS, "do_ocr": ocr}


def pdf_converter(ocr: bool = True, threads: int | None = None):
    """Docling's converter with `conversion_options(ocr)`. `threads` only changes speed, not output
    (default: Docling's own, 4 or OMP_NUM_THREADS), so it is not part of the cache key."""
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        PdfPipelineOptions,
        TableFormerMode,
        TableStructureOptions,
    )
    from docling.document_converter import DocumentConverter, PdfFormatOption

    o = conversion_options(ocr)
    opts = PdfPipelineOptions()
    opts.images_scale = o["images_scale"]
    opts.generate_picture_images = o["generate_picture_images"]
    opts.generate_table_images = o["generate_table_images"]
    opts.generate_page_images = o["generate_page_images"]
    opts.do_ocr = o["do_ocr"]
    opts.do_table_structure = o["do_table_structure"]
    opts.table_structure_options = TableStructureOptions(
        mode=TableFormerMode(o["table_mode"]), do_cell_matching=o["do_cell_matching"])
    if threads:
        opts.accelerator_options = AcceleratorOptions(num_threads=threads)
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def convert_pdf(pdf_path: Path, ocr: bool = True) -> DoclingDocument:
    t0 = time.time()
    doc = pdf_converter(ocr, docling_threads()).convert(pdf_path).document
    _log.info(f"📄 Docling conversion: {time.time() - t0:.1f}s, {len(doc.pages)} pages, "
              f"{len(doc.tables)} tables, {len(doc.pictures)} pictures (OCR {'on' if ocr else 'off'})")
    return doc


def convert_cached(pdf_path: Path, ocr: bool, cache: parse_cache.ConversionCache) -> tuple[DoclingDocument, dict]:
    """convert_pdf behind the conversion cache. Returns (document, {"key", "hit"})."""
    key = parse_cache.conversion_key(parse_cache.sha256_file(pdf_path), conversion_options(ocr),
                                     parse_cache.package_versions())
    t0 = time.time()
    doc = cache.load(key)
    if doc is not None:
        _log.info(f"♻️  Docling conversion reused from the cache ({time.time() - t0:.1f}s, {len(doc.pages)} pages)")
        return doc, {"key": key, "hit": True}
    doc = convert_pdf(pdf_path, ocr=ocr)
    if cache.store(key, doc, {"pdf": pdf_path.name}) is not None:
        _log.info(f"💾 Docling conversion cached as {key[:12]}…")
    return doc, {"key": key, "hit": False}


def convert_document(pdf_path: Path, ocr: dict, cache: parse_cache.ConversionCache) -> tuple[DoclingDocument, dict, dict]:
    """The conversion `ocr` (decide_ocr) asks for, plus auto mode's quality gate: when OCR was off and a
    table came back without text, convert again with OCR on. Returns (document, conversion, decision)."""
    doc, conversion = convert_cached(pdf_path, ocr["enabled"], cache)
    if ocr["mode"] == "auto" and not ocr["enabled"]:
        empty = tables_without_text(doc)
        if empty:
            ocr = {**ocr, "enabled": True, "retried": True,
                   "reason": f"{len(empty)} table(s) without text with OCR off (e.g. {', '.join(empty[:3])}): "
                             f"converted again with OCR"}
            _log.warning(f"🔁 {ocr['reason']}")
            progress.warning("Some tables had no text without OCR; reading the PDF again with OCR")
            doc, conversion = convert_cached(pdf_path, True, cache)
    return doc, conversion, ocr


# ─────────────────────────────────────────────
# TABLES
# ─────────────────────────────────────────────
def _table_images(table: TableItem, doc: DoclingDocument) -> list:
    """
    One crop per page fragment. FloatingItem.get_image returns the stored crop of
    the FIRST fragment for every prov_index, so for merged multi-page tables we
    crop each fragment from its page bitmap (DocItem.get_image) instead.
    """
    from docling_core.types.doc.document import DocItem
    imgs = []
    for i in range(len(table.prov or [])):
        try:
            img = DocItem.get_image(table, doc, prov_index=i)
            if img is None and i == 0:
                img = table.get_image(doc)
        except Exception:
            img = None
        if img is not None:
            imgs.append(img)
    return imgs


def process_tables(doc: DoclingDocument, llm: VisionLLM | None, repair: bool) -> tuple[dict, dict]:
    # Before ToC removal / merging: a recovered caption also tells the merge step that
    # a table starts fresh rather than continuing the previous page's table.
    report = {"captions_split": split_glued_captions(doc)}
    for f in report["captions_split"]:
        _log.info(f"✂️  Split a caption out of the cross-page paragraph {f['text']}: {f['caption'][:70]}")
    report["captions_attached"] = attach_orphan_captions(doc)
    for f in report["captions_attached"]:
        _log.info(f"🏷  Attached orphan caption to {f.get('table') or f.get('picture')}: {f['caption'][:70]}")
    report["toc_removed"] = remove_toc_tables(doc)
    # Merge before any ref is stored — docling renumbers refs on delete.
    report["multipage_merges"] = merge_multipage_tables(doc)
    for m in report["multipage_merges"]:
        _log.info(f"🔗 Merged multi-page table {m['from']} into {m['into']} (pages {m['pages']})")

    views = {}
    flagged: list[tuple[TableItem, list]] = []
    for i, table in enumerate(doc.tables):
        progress.step("Checking tables", i + 1, len(doc.tables))
        view = views[table.self_ref] = build_table_view(table, doc)
        if view.quality_flags and repair and llm is not None:
            flagged.append((table, _table_images(table, doc)))
    # A repair reads and rewrites only its own table (a view depends on nothing else), so they run side by side.
    jobs = [lambda t=t, imgs=imgs: repair_table(t, views[t.self_ref], doc, llm, images=imgs) for t, imgs in flagged]
    repairs = run_parallel(jobs, vision_workers(), "Repairing tables")
    for (table, _), outcome in zip(flagged, repairs):
        if outcome["accepted"]:
            view = views[table.self_ref] = build_table_view(table, doc)
            view.repaired_by = outcome["model"]
    report["repairs"] = repairs
    report["tables"] = len(views)
    report["flagged"] = sum(1 for v in views.values() if v.quality_flags)
    return views, report


def _ocr_table_lines(images: list) -> list[str]:
    """One independent local OCR pass over at most four crops, no network or model calls."""
    executable = shutil.which("tesseract")
    if executable is None:
        return []
    lines = []
    for image in images[:4]:
        try:
            result = subprocess.run([executable, "stdin", "stdout", "--psm", "6"],
                                    input=png_bytes(image, 2000), capture_output=True, timeout=10, check=True)
            lines.extend(line.strip() for line in result.stdout.decode("utf-8", errors="replace").splitlines() if line.strip())
        except (OSError, subprocess.SubprocessError):
            return []
    return lines


def run_parallel(jobs: list[Callable[[], object]], workers: int, label: str = "") -> list:
    """Each job's result, in job order; up to `workers` run at once (in this order, one at a time when 1). A job's
    exception is raised here, after the others finish. `label` reports progress as jobs complete."""
    if workers <= 1 or len(jobs) <= 1:
        out = []
        for n, job in enumerate(jobs, 1):
            out.append(job())
            if label:
                progress.step(label, n, len(jobs))
        return out
    with ThreadPoolExecutor(max_workers=min(workers, len(jobs)), thread_name_prefix="vision") as pool:
        futures = [pool.submit(job) for job in jobs]
        for n, _ in enumerate(as_completed(futures), 1):
            if label:
                progress.step(label, n, len(jobs))
        return [f.result() for f in futures]


def repair_table(table: TableItem, view, doc: DoclingDocument, llm: VisionLLM, images: list | None = None) -> dict:
    """`images`: the table's crops (`_table_images`), when the caller cut them already."""
    outcome = {"ref": table.self_ref, "flags": view.quality_flags, "accepted": False, "model": ""}
    images = _table_images(table, doc) if images is None else images
    max_imgs = llm.max_images()
    if not images or max_imgs == 0:
        outcome["reason"] = "no table image / no vision model"
        return outcome
    images = images[:max_imgs]
    original_text = " ".join(c.text or "" for c in table.data.table_cells)
    # The answer's size: the grid's cells, or the printed words when the parser stacked several values into
    # one cell (LoRA Table 9: 80 cells holding 300 words, whose repair came back as truncated JSON).
    n_cells = max(1, table.data.num_rows * table.data.num_cols)
    if stacks_numbers(view):
        n_cells = max(n_cells, len(original_text.split()))
    prompt = TABLE_PROMPT.format(
        multi=" (the table continues across the images, in order)" if len(images) > 1 else "",
        caption=view.caption or "(none)",
        flags=", ".join(view.quality_flags),
        draft=render_table_markdown(view)[:6000],
    )
    orig_nums = len(numeric_tokens(original_text))
    feedback = ""
    ocr_lines = None
    # Two attempts: a rejected answer is sent back with the reason (DeepSeek-OCR Table 4
    # came back with one short row on the first try and was left broken).
    for attempt in (1, 2):
        try:
            res = llm.generate(prompt + feedback, system=TABLE_SYSTEM,
                               images=[png_bytes(i, 2000) for i in images],
                               schema=RepairedTable, max_tokens=min(16_000, 600 + 14 * n_cells))
        except LLMUnavailable as e:
            outcome["reason"] = sanitize(e)
            outcome["failed"] = True            # the call itself failed, as opposed to a rejected answer
            return outcome

        t: RepairedTable = res.parsed
        # "2.3 \\cdot 10^{19}" → "2.3 × 10^19": LaTeX would read as new digits and the table as rejected
        # (Attention Table 2, whose FLOPs Docling flattened to "2.3 · 1019").
        for r in t.rows:
            r.cells = [normalise_repaired_cell(c) for c in r.cells]
        outcome["model"], outcome["attempts"] = res.model, attempt
        width = len(t.columns)
        if not t.readable or width == 0 or not t.rows:
            outcome["reason"] = "model reported unreadable / empty"
            return outcome
        ragged = [i for i, r in enumerate(t.rows) if len(r.cells) != width]
        if ragged:
            outcome["reason"] = "ragged rows in repair"
            feedback = (f"\n\nYOUR PREVIOUS ANSWER WAS REJECTED: it has {width} columns but body rows "
                        f"{', '.join(str(i + 1) for i in ragged[:8])} have a different number of cells. "
                        f"Every row must have exactly {width} cells; use \"\" for an empty cell and never "
                        f"put two values in one cell.")
            continue
        # A spanning value the model wrote under one of its columns goes back under all of them.
        filled, spanned = restore_spanned_copies(view, [r.cells for r in t.rows], [c.path for c in t.columns])
        for r, cells in zip(t.rows, filled):
            r.cells = cells
        outcome["spanned_copies"] = spanned
        repaired_text = " ".join(c for r in t.rows for c in r.cells)
        agree = number_agreement(original_text, repaired_text)
        new_nums = len(numeric_tokens(repaired_text))
        outcome.update(number_agreement=round(agree, 3), numbers_before=orig_nums, numbers_after=new_nums)
        validation = validate_table_repair(view, [r.cells for r in t.rows], ocr_lines, [c.path for c in t.columns])
        if validation["needs_ocr"] and ocr_lines is None:
            ocr_lines = _ocr_table_lines(images)
            outcome["ocr"] = {"attempted": True, "crops": min(4, len(images)),
                              "lines": len(ocr_lines), "method": "local_tesseract"}
            validation = validate_table_repair(view, [r.cells for r in t.rows], ocr_lines, [c.path for c in t.columns])
        outcome["validation"] = validation
        if validation["restored_exponents"]:  # their digits are the text layer's own (`restores_exponent`)
            restored = " ".join(c["value"] for c in validation["restored_exponents"])
            agree = number_agreement(f"{original_text} {restored}", repaired_text)
            outcome["number_agreement"] = round(agree, 3)
        # Keep the original rearrangement guard. OCR may corroborate new digits, but
        # cannot override a changed trusted cell or a missing original row.
        recovery = validation["mode"] == "digit_recovery" and validation["accepted"]
        if not validation["accepted"] or (not recovery and (agree < 0.9 or new_nums < 0.8 * orig_nums)):
            outcome["reason"] = "numbers disagree with PDF text layer"
            feedback = ("\n\nYOUR PREVIOUS ANSWER WAS REJECTED: preserve every original row and trusted numeric cell. "
                        "New digits need independent OCR corroboration in the same labelled row. "
                        "Copy the printed cells exactly; do not fill missing values by inference.")
            continue
        outcome.pop("reason", None)
        break
    else:
        _log.info(f"   ✗ Table repair rejected for {table.self_ref}: {outcome.get('reason')}")
        return outcome

    table.data = table_data_from_paths([c.path for c in t.columns],
                                       [r.cells for r in t.rows], [r.group for r in t.rows])
    outcome["accepted"] = True
    _log.info(f"   ✓ Table {table.self_ref} repaired by {res.model} "
              f"(flags={view.quality_flags}, agreement={agree:.2f})")
    return outcome


# ─────────────────────────────────────────────
# FIGURES
# ─────────────────────────────────────────────
_FIG_REF_RE = re.compile(r"\b(?:fig(?:ure)?s?\.?)\s*(\d+)", re.IGNORECASE)
_FIG_CAPTION_NUM = re.compile(r"^\s*(?:fig(?:ure)?\.?)\s*(\d+)", re.IGNORECASE)


class FigureContext:
    """Precomputed once per document (v1 re-listed all items for every figure)."""

    def __init__(self, doc: DoclingDocument):
        self.doc = doc
        self.caps = caption_refs(doc)
        self.items = [it for it, _ in doc.iterate_items()]
        self.pos = {it.self_ref: i for i, it in enumerate(self.items)}
        self.mentions: dict[str, list[str]] = {}
        for it in self.items:
            if isinstance(it, TextItem) and it.self_ref not in self.caps and it.text:
                for m in _FIG_REF_RE.finditer(it.text):
                    s = max(0, m.start() - 200)
                    self.mentions.setdefault(m.group(1), []).append(it.text[s: m.end() + 300])

    def for_picture(self, pic: PictureItem) -> dict:
        caption = caption_of(pic, self.doc)
        num = _FIG_CAPTION_NUM.match(caption)
        mentions = self.mentions.get(num.group(1), [])[:2] if num else []
        i = self.pos.get(pic.self_ref, 0)
        before = []
        for it in reversed(self.items[max(0, i - 6): i]):
            if isinstance(it, TextItem) and it.self_ref not in self.caps and it.text:
                before.insert(0, it.text)
                if sum(map(len, before)) > 300:
                    break
        return {"caption": caption, "mentions": mentions, "before": " ".join(before)[-300:]}


def _context_block(ctx: dict) -> str:
    lines = []
    if ctx["caption"]:
        lines.append(f"Figure caption: {ctx['caption']}")
    for m in ctx["mentions"]:
        lines.append(f"Paper text referring to this figure: …{m.strip()}…")
    if ctx["before"] and not ctx["mentions"]:
        lines.append(f"Text just before the figure: …{ctx['before']}")
    return "\n".join(lines) + "\n" if lines else "No caption or context available.\n"


def _skip_reason(image, has_caption: bool) -> str | None:
    """v1 guards: tiny images, divider lines, small banners without a caption."""
    w, h = image.width, image.height
    if w < 50 or h < 50:
        return "tiny"
    ar = w / h if h else 0
    if w * h < 15_000 or ar > 8.0 or ar < 0.15:
        return "micro/line"
    if (ar > 4.0 or ar < 0.25) and w < 800 and not has_caption:
        return "banner/logo"
    return None


def _set_description(pic: PictureItem, text: str, created_by: str) -> None:
    field = DescriptionMetaField(text=text, created_by=created_by)
    if pic.meta is not None:
        pic.meta.description = field
    else:
        pic.meta = PictureMeta(description=field)


def _clean_description(text: str) -> str:
    for p in STRIP_PATTERNS:
        text = re.sub(p, "", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _format_data_points(points: list[DataPoint]) -> tuple[str, str]:
    """Readable 'Values shown' sentence + v1-compatible [KV: ...] tag."""
    pts = [p for p in points if numeric_tokens(p.value)]
    if not pts:
        return "", ""
    def safe(s: str) -> str:            # keep the [KV: k=v, ...] grammar parseable
        return re.sub(r"[,=\]\[|]", " ", s).strip()

    readable = "; ".join(
        f"{p.entity} — {p.metric}{' on ' + p.dataset if p.dataset else ''}: {p.value}" for p in pts[:40])
    kv = ", ".join(
        "|".join(x for x in (safe(p.entity), safe(p.metric), safe(p.dataset)) if x)
        + "=" + safe(p.value)
        for p in pts[:40])
    return f"Values shown: {readable}.", f"[KV: {kv}]"


def _page_of(item) -> int | None:
    return item.prov[0].page_no if getattr(item, "prov", None) else None


def process_figures(doc: DoclingDocument, llm: VisionLLM | None, title: str,
                    max_figures: int | None, events: list[dict] | None = None) -> tuple[dict, dict]:
    """`events`, when given, gets one {ref, page, status, reason} per figure that was failed, skipped or
    retried (recorded in the parse report). Nothing else about the result changes."""
    ctx_index = FigureContext(doc)
    log = events if events is not None else []

    def note(pic, status: str, reason: str) -> None:
        log.append({"ref": pic.self_ref, "page": _page_of(pic), "status": status, "reason": reason})

    def describe(prompt: str, img: bytes) -> tuple[LLMResult, FigureAnalysis, bool]:
        if llm is None:
            raise LLMUnavailable("no vision model")
        res = llm.generate(prompt, system=FIGURE_SYSTEM, images=[img], schema=FigureAnalysis, max_tokens=1200)
        fa: FigureAnalysis = res.parsed
        retried = False
        if fa.image_readable and any(m in fa.description.lower() for m in SOFT_HALLUCINATION_MARKERS):
            retried = True
            res = llm.generate(
                prompt + "\n\nDescribe ONLY what is visibly drawn in the image; "
                         "if the context does not match the image, ignore the context.",
                system=FIGURE_SYSTEM, images=[img], schema=FigureAnalysis, max_tokens=1200)
            fa = res.parsed
            if any(m in fa.description.lower() for m in SOFT_HALLUCINATION_MARKERS):
                fa.image_readable = False
        return res, fa, retried

    # What each picture needs, before any call: the loop below decides exactly as it did one figure at a time, but
    # the calls it will make are already running. Every first copy of an image the guard keeps is described, so
    # those are started early; a later copy whose first one failed is still described in the loop, on its own.
    # A --max-figures cap depends on which calls succeed, so a capped run stays one call at a time.
    prepared: dict[str, tuple] = {}
    for pic in doc.pictures:
        image = pic.get_image(doc)
        ctx = ctx_index.for_picture(pic) if image is not None else {}
        reason = _skip_reason(image, bool(ctx["caption"])) if image is not None else ""
        img = png_bytes(image, 1600) if image is not None and not reason else b""
        prepared[pic.self_ref] = (image, ctx, reason, img, hashlib.md5(img).hexdigest() if img else "")
    early: dict[str, Future] = {}
    workers = vision_workers()
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="figures") \
        if llm is not None and max_figures is None and workers > 1 else None
    if pool is not None:
        firsts: set[str] = set()
        for pic in doc.pictures:
            image, ctx, reason, img, digest = prepared[pic.self_ref]
            if img and digest not in firsts:
                firsts.add(digest)
                early[pic.self_ref] = pool.submit(
                    describe, FIGURE_PROMPT.format(title=title, context=_context_block(ctx)), img)

    seen: dict[str, dict] = {}
    records: dict[str, dict] = {}
    stats = {"described": 0, "skipped_guard": 0, "duplicates": 0, "failed": 0, "hallucination_skips": 0}

    for n, pic in enumerate(doc.pictures):
        progress.step("Describing figures", n + 1, len(doc.pictures))
        image, ctx, reason, img, digest = prepared[pic.self_ref]
        if image is None:
            note(pic, "skipped", "no_image")
            continue
        if reason:
            note(pic, "skipped", reason)
            _set_description(pic, "[OTHER]\nSmall decorative image, logo, or publisher banner.", "guard")
            stats["skipped_guard"] += 1
            records[pic.self_ref] = {"type": "OTHER", "skipped": reason}
            continue

        if digest in seen:
            cached = seen[digest]
            _set_description(pic, cached["text"], "dedup")
            records[pic.self_ref] = {**cached["record"], "duplicate_of": cached["ref"]}
            stats["duplicates"] += 1
            continue

        if llm is None or (max_figures is not None and stats["described"] >= max_figures):
            note(pic, "skipped", "vision_unavailable" if llm is None else "figure_cap")
            continue

        try:
            job = early.pop(pic.self_ref, None)
            res, fa, retried = job.result() if job is not None else \
                describe(FIGURE_PROMPT.format(title=title, context=_context_block(ctx)), img)
        except LLMUnavailable as e:
            _log.error(f"   Figure {pic.self_ref}: {e}")
            stats["failed"] += 1
            note(pic, "failed", sanitize(e))
            continue

        if not fa.image_readable:
            stats["hallucination_skips"] += 1
            note(pic, "skipped", "unreadable")
            records[pic.self_ref] = {"type": fa.figure_type, "skipped": "unreadable/hallucination"}
            continue

        desc = _clean_description(fa.description)
        values_line, kv = _format_data_points(fa.data_points)
        text = f"[{fa.figure_type}]\n{desc}"
        if values_line:
            text += f"\n{values_line}"
        if kv:
            text += f"\n{kv}"
        _set_description(pic, text, f"richy_v2:{res.model}")
        record = {
            "type": fa.figure_type, "description": desc, "caption": ctx["caption"],
            "data_points": [p.model_dump() for p in fa.data_points],
            "pages": [p.page_no for p in pic.prov] if pic.prov else [], "model": res.model,
            "index": n,
        }
        records[pic.self_ref] = record
        seen[digest] = {"text": text, "record": record, "ref": pic.self_ref}
        stats["described"] += 1
        if retried:
            note(pic, "repaired", "retried_after_unreliable_description")
        _log.info(f"🖼  {pic.self_ref} → [{fa.figure_type}] "
                  f"({len(fa.data_points)} data points, {res.model})")
    if pool is not None:
        pool.shutdown()
    return records, stats


# ─────────────────────────────────────────────
# FORMULAS
# ─────────────────────────────────────────────
def _formula_items(doc: DoclingDocument) -> list[TextItem]:
    out = []
    for it, _ in doc.iterate_items():
        if isinstance(it, FormulaItem) or (isinstance(it, TextItem) and it.label == DocItemLabel.FORMULA):
            if it.prov:
                out.append(it)
    return out


def _transcribe_batch(batch: list[tuple[TextItem, bytes]], llm: VisionLLM) -> dict[int, str]:
    try:
        res = llm.generate(FORMULA_PROMPT.format(n=len(batch)), images=[b for _, b in batch],
                           schema=FormulaBatch, max_tokens=400 + 300 * len(batch))
        return {f.index: f.latex.strip() for f in res.parsed.formulas}
    except LLMUnavailable:
        if len(batch) == 1:
            return {}
        mid = len(batch) // 2           # e.g. fell back to a model with a 3-image limit
        left = _transcribe_batch(batch[:mid], llm)
        right = _transcribe_batch(batch[mid:], llm)
        return {**left, **{k + mid: v for k, v in right.items()}}


def process_formulas(doc: DoclingDocument, llm: VisionLLM, batch_size: int = 8,
                     events: list[dict] | None = None) -> dict:
    """`events`, when given, gets one {ref, page, reason} per cropped formula that stayed untranscribed."""
    items = _formula_items(doc)
    crops: list[tuple[TextItem, bytes]] = []
    for it in items:
        try:
            img = it.get_image(doc)
        except Exception:
            img = None
        if img is None or img.width * img.height < 3_000:
            continue
        crops.append((it, png_bytes(img, 1200)))

    size = max(1, min(batch_size, llm.max_images() or 1))
    replaced = 0
    for start in range(0, len(crops), size):
        progress.step("Transcribing formulas", start // size + 1, (len(crops) + size - 1) // size)
        batch = crops[start: start + size]
        latex = _transcribe_batch(batch, llm)
        for i, (it, _) in enumerate(batch):
            tex = latex.get(i, "")
            if tex and len(tex) < 2000:
                it.orig = it.orig or it.text
                it.text = tex
                replaced += 1
            elif events is not None:
                events.append({"ref": it.self_ref, "page": _page_of(it),
                               "reason": "too long to be a formula" if tex else "no transcription returned"})
    _log.info(f"∑  Formulas: {replaced}/{len(crops)} transcribed "
              f"({(len(crops) + size - 1) // size if crops else 0} requests, batch={size})")
    return {"formulas": len(items), "cropped": len(crops), "transcribed": replaced, "batch_size": size}


# ─────────────────────────────────────────────
# OUTPUT
# ─────────────────────────────────────────────
def save_pictures(doc: DoclingDocument, pics_dir: Path) -> int:
    """Same file naming as v1 (pic_{n}_{ref}.png) — server.js parses the index."""
    pics_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for pic in doc.pictures:
        n += 1
        img = pic.get_image(doc)
        if img is not None:
            img.save(pics_dir / f"pic_{n}_{pic.self_ref.replace('/', '_')}.png")
    return n


def strip_page_images(doc: DoclingDocument) -> None:
    """Page bitmaps were only needed for crops; dropping them keeps the JSON small."""
    for page in doc.pages.values():
        page.image = None
    for t in doc.tables:
        t.image = None


def _write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    """Outputs are renamed into place, so a crash never leaves a half-written file for kg_v2 or server.js."""
    parse_cache.write_atomic(path, text.encode(encoding))


def main() -> None:
    ap = argparse.ArgumentParser(description="richy_v2 — PDF parsing + enrichment")
    ap.add_argument("pdf", nargs="?", default="data/deepseek.pdf")
    ap.add_argument("--out-dir", default=str(OUT_DIR_DEFAULT))
    ap.add_argument("--server-compat", action="store_true",
                    help="also write enriched_output.md + extracted_assets/pictures for server.js")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--no-formulas", action="store_true")
    ap.add_argument("--no-table-repair", action="store_true")
    ap.add_argument("--max-figures", type=int, default=None, help="cap VLM figure calls (testing)")
    args = ap.parse_args()

    pdf = Path(args.pdf)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = pdf.stem
    t_start = time.time()

    progress.step("Reading the PDF layout, tables and text (Docling)")
    ocr = decide_ocr(pdf, ocr_mode())
    _log.info(f"🔎 OCR {'on' if ocr['enabled'] else 'off'}: {ocr['reason']}")
    cmode, cdir = parse_cache.cache_mode(), parse_cache.cache_dir()
    doc, conversion, ocr = convert_document(pdf, ocr, parse_cache.ConversionCache(cdir, cmode))
    progress.step(f"Parsed {len(doc.pages)} pages: {len(doc.tables)} tables, {len(doc.pictures)} pictures")
    widened = widen_pictures(doc, pdf_figure_boxes(pdf))
    for w in widened:
        _log.info(f"🖼  Widened the crop of {w['ref']} (page {w['page']}) to the whole figure")
    sections, _, pseudo = build_section_index(doc)
    title = detect_title(doc, fallback=stem)
    _log.info(f"📰 Title: {title} | {len(sections) - 1} sections, {len(pseudo)} pseudo-headings demoted")

    need_vision = not (args.no_figures and args.no_formulas and args.no_table_repair)
    vlm = parse_cache.CachedLLM(LLM("vision"), cdir, cmode) if need_vision else None

    table_views, table_report = process_tables(doc, vlm, repair=not args.no_table_repair)
    figure_events: list[dict] = []
    formula_events: list[dict] = []
    fig_records, fig_stats = ({}, {}) if args.no_figures else \
        process_figures(doc, vlm, title, args.max_figures, figure_events)
    formula_report = {} if args.no_formulas or vlm is None else process_formulas(doc, vlm, events=formula_events)

    # Re-index after enrichment (pseudo-heading refs are stable: only tables were deleted).
    _, _, pseudo = build_section_index(doc)
    markdown = render_markdown(doc, table_views, pseudo)

    progress.step("Writing the document, markdown and figure files")
    pics_dir = out_dir / "pictures" / stem
    if pics_dir.exists():
        shutil.rmtree(pics_dir)
    n_pics = save_pictures(doc, pics_dir)

    strip_page_images(doc)
    doc_json = out_dir / f"{stem}.json"
    _write_text(doc_json, json.dumps(doc.export_to_dict()), encoding="utf-8")
    _write_text(out_dir / f"{stem}.md", markdown, encoding="utf-8")
    _write_text(out_dir / f"{stem}.tables.json",
        json.dumps({ref: v.to_dict() for ref, v in table_views.items()}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    _write_text(out_dir / f"{stem}.figures.json",
        json.dumps(fig_records, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_text(Path("enriched_output_v2.md"), markdown, encoding="utf-8")

    if args.server_compat:
        _write_text(Path("enriched_output.md"), markdown, encoding="utf-8")
        compat_dir = Path("extracted_assets/pictures")
        compat_dir.mkdir(parents=True, exist_ok=True)
        for f in pics_dir.glob("*.png"):
            shutil.copy2(f, compat_dir / f.name)

    report = {
        "pdf": str(pdf), "stem": stem, "title": title, "seconds": round(time.time() - t_start, 1),
        "pages": len(doc.pages), "sections": len(sections) - 1, "pseudo_headings": len(pseudo), "ocr": ocr,
        "tables": table_report, "figures": fig_stats, "formulas": formula_report,
        # Record per-item parse outcomes alongside the extracted document.
        "options": {"figures": not args.no_figures, "formulas": not args.no_formulas,
                    "table_repair": not args.no_table_repair, "max_figures": args.max_figures},
        "figure_events": figure_events, "formula_events": formula_events if formula_report else None,
        "pictures_saved": n_pics, "pictures_widened": widened, "llm_usage": vlm.usage if vlm else {},
        "cache": {"mode": cmode, "conversion_hit": conversion["hit"], "conversion_key": conversion["key"],
                  "vlm": vlm.stats if vlm else {}},
    }
    _write_text(out_dir / f"{stem}.parse_report.json", json.dumps(report, indent=2), encoding="utf-8")
    _write_text(out_dir / "latest.json", json.dumps({
        "stem": stem, "doc_json": str(doc_json), "pdf": str(pdf), "title": title,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=2), encoding="utf-8")

    print("\n--- richy_v2 complete ---")
    print(f"Document JSON : {doc_json}")
    print(f"Markdown      : enriched_output_v2.md  (+ {out_dir / (stem + '.md')})")
    print(f"Tables        : {table_report['tables']} kept, {len(table_report['multipage_merges'])} "
          f"multi-page merges, {table_report['toc_removed']} ToC removed, "
          f"{sum(r['accepted'] for r in table_report['repairs'])}/{len(table_report['repairs'])} repairs accepted")
    if fig_stats:
        print(f"Figures       : {fig_stats}")
    if formula_report:
        print(f"Formulas      : {formula_report}")
    if vlm:
        print(vlm.usage_report())


if __name__ == "__main__":
    sys.exit(main())
