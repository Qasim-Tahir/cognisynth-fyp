"""
kg_v2.py — Stage 2 v2: knowledge-graph construction (Neo4j).

v1 (kg.py) is untouched; this file is a side-by-side alternative.
See decisions.md §3 for the full rationale. Summary of what changed:

  Input      reads richy_v2's DoclingDocument (scratch/v2/<stem>.json). No silent
             fallback to re-parsing markdown (v1's fallback put every item on page 1
             and lost all tables).
  Sections   real hierarchy (3 > 3.2 > 3.2.1), canonical *roles* (method, results,
             limitations, ...), pseudo-headings demoted, "6 References" / "REFERENCES"
             skipped (v1 compared names exactly, so numbered References were mined).
  Chunking   section-scoped paragraph packing (~1200 chars) instead of one chunk per
             element; tables chunked by rows with caption + composite header repeated
             in every chunk (v1 split tables with a sentence regex).
  Extraction one LLM call per ~3.5K-char window (3-5× fewer calls than per-chunk),
             closed relation set with domain/range checks, relations carry the
             chunk id that states them, SCORED_ON carries value/dataset/setting.
  Tables     the LLM only types the columns (metric / dataset / setting / label);
             SCORED_ON edges are generated *by code* from the cells, so values are
             copied, never generated.
  Resolution global pass after extraction: acronym ↔ long-form aliases mined from
             the paper ("Mixture-of-Experts (MoE)"), fuzzy merge with digit guard
             (GPT-3 ≠ GPT-4), weighted type voting, most-frequent surface form as the
             display name, grounding check (entity must occur in its source text).
  Graph      Paper / Section(hierarchy, role) / Chunk(order, NEXT, role, pages) /
             Entity(aliases, mentions) ; every relation has source_chunks + evidence;
             SCORED_ON is MERGEd per (dataset, setting) so results on different
             benchmarks no longer overwrite each other.
  Embeddings BAAI/bge-m3 (1024-d) — the model summarize.py and qa_engine.py query
             with. v1 stored bge-small (384-d) vectors: a dimension mismatch.
  Resume     extraction results cached per window content hash (no stale
             index-based checkpoint; v1's file name didn't match the one server.js
             deletes).

Usage
    python kg_v2.py data/paper.pdf            # same arg as richy_v2 → uses scratch/v2/<stem>.json
    python kg_v2.py                           # latest richy_v2 output
    python kg_v2.py data/paper.pdf --dry-run  # no Neo4j: writes scratch/v2/<stem>.graph.json only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import tempfile
import re
import queue
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import Future
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

from dotenv import load_dotenv
from pydantic import BaseModel

from docling_core.types.doc import (
    DocItemLabel,
    DoclingDocument,
    FormulaItem,
    PictureItem,
    SectionHeaderItem,
    TableItem,
    TextItem,
)

from doc_utils import (
    NON_CONTENT_ROLES,
    SectionInfo,
    TableView,
    attach_orphan_captions,
    caption_of,
    build_section_index,
    build_table_view,
    caption_refs,
    table_home_sections,
    table_mentions,
    detect_title,
    is_numeric_cell,
    numeric_tokens,
    parse_result_quantity,
    join_digit_groups,
    result_quantities_in_text,
    picture_description,
    strip_citations,
    table_text_chunks,
)
from llm_client import LLM, LLMUnavailable
from settings import neo4j_settings
import model_cache
import parse_cache
import progress
from doc_utils import sanitize

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
_log = logging.getLogger("kg_v2")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD = neo4j_settings()   # settings.py: same env vars and defaults

EMBEDDING_MODEL = "BAAI/bge-m3"     # must match summarize.py / summarize_v2.py / qa_engine.py
EMBED_DIM = 1024
OUT_DIR_DEFAULT = Path("scratch/v2")

CHUNK_TARGET = 1200        # retrieval chunk size (chars)
CHUNK_MIN = 350            # don't emit tiny chunks unless the section ends
TABLE_CHUNK = 1800
NER_WINDOW = 3500          # chars of text per extraction call
PROMPT_VERSION = "kg_v2.3"  # bump to invalidate the extraction cache

ENTITY_TYPES = ("MODEL", "DATASET", "METRIC", "TECHNIQUE", "TASK", "ARCHITECTURE_COMPONENT")
RELATION_TYPES = ("TRAINED_ON", "EVALUATED_ON", "SCORED_ON", "USES",
                  "HAS_COMPONENT", "PERFORMS", "DERIVED_FROM")
# Domain / range per relation — anything else is dropped (or flipped if reversed).
RELATION_SIGNATURES: dict[str, tuple[set[str], set[str]]] = {
    "TRAINED_ON":    ({"MODEL"}, {"DATASET"}),
    "EVALUATED_ON":  ({"MODEL"}, {"DATASET"}),
    "SCORED_ON":     ({"MODEL"}, {"METRIC"}),
    "USES":          ({"MODEL", "ARCHITECTURE_COMPONENT", "TECHNIQUE"}, {"TECHNIQUE", "ARCHITECTURE_COMPONENT"}),
    "HAS_COMPONENT": ({"MODEL", "ARCHITECTURE_COMPONENT"}, {"ARCHITECTURE_COMPONENT"}),
    "PERFORMS":      ({"MODEL", "TECHNIQUE"}, {"TASK"}),
    "DERIVED_FROM":  ({"MODEL"}, {"MODEL"}),
}
# Type implied for a relation endpoint the LLM forgot to list as an entity.
_IMPLIED_TYPE = {
    ("TRAINED_ON", "tgt"): "DATASET", ("EVALUATED_ON", "tgt"): "DATASET",
    ("SCORED_ON", "tgt"): "METRIC", ("PERFORMS", "tgt"): "TASK",
    ("HAS_COMPONENT", "tgt"): "ARCHITECTURE_COMPONENT",
    ("TRAINED_ON", "src"): "MODEL", ("EVALUATED_ON", "src"): "MODEL",
    ("SCORED_ON", "src"): "MODEL", ("DERIVED_FROM", "src"): "MODEL", ("DERIVED_FROM", "tgt"): "MODEL",
}

# ─────────────────────────────────────────────
# NOISE FILTERS (from v1, minus paper-specific entries)
# ─────────────────────────────────────────────
GENERIC_BLACKLIST = frozenset({
    "model", "models", "dataset", "datasets", "metric", "metrics", "encoder", "decoder",
    "layer", "layers", "module", "modules", "text", "image", "images", "data", "input",
    "output", "result", "results", "overall", "performance", "approach", "method", "methods",
    "system", "network", "architecture", "framework", "training", "inference", "evaluation",
    "experiment", "experiments", "tokens", "token", "lines", "detection", "perception",
    "baseline", "baselines", "benchmark", "benchmarks", "task", "tasks", "technique",
    "llms", "vlms", "llm", "vlm", "tiny", "small", "large", "base", "mini",
    "figure", "table", "section", "chapter", "appendix", "equation",
    "fitz", "pymupdf", "pdfminer", "pillow", "numpy", "torch", "pytorch", "transformers",
    "a100", "v100", "h100", "h800", "gpu", "gpus", "cpu", "tpu",
    "large language model", "large language models", "vision language model",
    "vision-language model", "vision-language models", "state-of-the-art",
    "state-of-the-art performance", "our model", "our method", "the model", "proposed method",
})
BLACKLIST_PATTERNS = [re.compile(p, re.IGNORECASE) for p in (
    r"^(figure|fig\.?|table|tab\.?|eq\.?|equation|section|step|condition)\s*\d+",
    # An e-mail address or an @handle, not an "@k" metric (Recall@1, nDCG@10, pass@1, mAP@0.5).
    r"^\d+(\.\d+)?\s*[%x×]?$", r"^[a-z]$", r"^https?://", r"arxiv", r"[\w.+-]+@[a-z][\w-]*\.[a-z]{2,}", r"^@",
    r"\b[A-Z]\d{2,4}-\d{2,3}[GB]\b", r"^[a-z-]+\.(com|org|io|ai|net)\b",
)]
# Generic, cross-paper type priors (votes, not hard overrides).
TYPE_PRIORS = {
    "mmlu": "DATASET", "humaneval": "DATASET", "gsm8k": "DATASET", "imagenet": "DATASET",
    "coco": "DATASET", "squad": "DATASET", "glue": "DATASET", "superglue": "DATASET",
    "accuracy": "METRIC", "f1": "METRIC", "bleu": "METRIC", "rouge": "METRIC", "perplexity": "METRIC",
    "editdistance": "METRIC", "precision": "METRIC", "recall": "METRIC", "map": "METRIC", "fid": "METRIC",
}
CAPTION_CHARS = 120  # of a table's caption kept on its SCORED_ON edges, to tell same-named rows of two tables apart
_GENERIC_MODEL_SUFFIX = re.compile(r"\s+(model|system|framework|network)s?$", re.IGNORECASE)
_ABBREV = {"e.g.", "i.e.", "et al.", "fig.", "figs.", "eq.", "eqs.", "vs.", "cf.", "sec.", "tab.", "no."}


# ─────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────
@dataclass
class Chunk:
    id: str
    order: int
    text: str
    section_id: str
    section: str
    section_path: list[str]
    role: str
    type: str                      # text | table | picture
    pages: list[int]
    refs: list[str]
    figure_type: str = ""
    table_ref: str = ""
    table_rows: list[int] = field(default_factory=list)   # [first, last_exclusive]

    @property
    def page(self) -> Optional[int]:
        return self.pages[0] if self.pages else None


@dataclass
class Window:
    id: str
    kind: str                      # text | table
    chunk_ids: list[str]
    text: str
    section: str
    table_ref: str = ""


# ─────────────────────────────────────────────
# STEP 1 — LOAD
# ─────────────────────────────────────────────
def resolve_doc_json(pdf_arg: Optional[str], doc_json: Optional[str], out_dir: Path) -> Path:
    if doc_json:
        return Path(doc_json)
    if pdf_arg:
        p = out_dir / f"{Path(pdf_arg).stem}.json"
        if p.exists():
            return p
        raise SystemExit(f"❌ {p} not found — run `python richy_v2.py {pdf_arg}` first.")
    latest = out_dir / "latest.json"
    if latest.exists():
        return Path(json.loads(latest.read_text())["doc_json"])
    raise SystemExit("❌ No richy_v2 output found — run richy_v2.py first.")


def load_document(path: Path) -> DoclingDocument:
    _log.info(f"📄 Loading {path}")
    doc = DoclingDocument.model_validate_json(path.read_text(encoding="utf-8"))
    # No-op for documents from the current richy_v2; repairs ones parsed before the fix.
    for f in attach_orphan_captions(doc):
        _log.info(f"🏷  Attached orphan caption to {f.get('table') or f.get('picture')}: {f['caption'][:70]}")
    return doc


# ─────────────────────────────────────────────
# STEP 2 — CHUNK
# ─────────────────────────────────────────────
def split_sentences(text: str) -> list[str]:
    """Sentence split that does not break at 'e.g.', 'Fig. 3', 'et al.'."""
    parts, start = [], 0
    for m in re.finditer(r"[.!?](?=\s+[A-Z0-9(\[])", text):
        end = m.end()
        tail = text[max(start, end - 7): end].lower()
        if any(tail.endswith(a) for a in _ABBREV):
            continue
        parts.append(text[start:end].strip())
        start = end
    if start < len(text):
        parts.append(text[start:].strip())
    return [p for p in parts if p]


def _pack_paragraphs(paras: list[tuple[str, str, Optional[int]]]) -> list[tuple[str, list[str], list[int]]]:
    """Greedy packing of (text, ref, page) paragraphs into ~CHUNK_TARGET chunks."""
    pieces: list[tuple[str, str, Optional[int]]] = []
    for text, ref, page in paras:
        if len(text) <= CHUNK_TARGET:
            pieces.append((text, ref, page))
            continue
        sents, buf = split_sentences(text), []
        for s in sents:                       # long paragraph: sentence windows, 1-sentence overlap
            if buf and sum(len(x) + 1 for x in buf) + len(s) > CHUNK_TARGET:
                pieces.append((" ".join(buf), ref, page))
                buf = buf[-1:] if len(buf[-1]) < 300 else []
            buf.append(s)
        if buf:
            pieces.append((" ".join(buf), ref, page))

    out: list[tuple[str, list[str], list[int]]] = []
    cur, refs, pages = [], [], []
    for text, ref, page in pieces:
        if cur and sum(len(x) + 2 for x in cur) + len(text) > CHUNK_TARGET \
                and sum(len(x) for x in cur) >= CHUNK_MIN:
            out.append(("\n\n".join(cur), refs, pages))
            cur, refs, pages = [], [], []
        cur.append(text)
        if ref not in refs:
            refs.append(ref)
        if page is not None and page not in pages:
            pages.append(page)
    if cur:
        out.append(("\n\n".join(cur), refs, pages))
    return out


def _page_of(item) -> Optional[int]:
    return item.prov[0].page_no if getattr(item, "prov", None) else None


def build_chunks(doc: DoclingDocument) -> tuple[list[Chunk], list[SectionInfo], dict[str, TableView]]:
    sections, item_section, pseudo = build_section_index(doc)
    sec_by_id = {s.id: s for s in sections}
    table_home = table_home_sections(doc, sections, item_section)
    caps = caption_refs(doc)
    chunks: list[Chunk] = []
    views: dict[str, TableView] = {}
    paras: list[tuple[str, str, Optional[int]]] = []
    para_sec: Optional[SectionInfo] = None

    def emit(text: str, sec: SectionInfo, ctype: str, refs: list[str], pages: list[int], **kw) -> None:
        chunks.append(Chunk(
            id=f"chunk_{len(chunks):05d}", order=len(chunks), text=text, section_id=sec.id,
            section=sec.title, section_path=sec.path, role=sec.role, type=ctype,
            pages=pages, refs=refs, **kw))

    def flush() -> None:
        nonlocal paras
        if paras and para_sec is not None:
            for text, refs, pages in _pack_paragraphs(paras):
                emit(text, para_sec, "text", refs, pages)
        paras = []

    for it, _ in doc.iterate_items():
        ref = it.self_ref
        sec = sec_by_id[item_section.get(ref, "sec_000")]
        if para_sec is None or sec.id != para_sec.id:
            flush()
            para_sec = sec
        if sec.role in NON_CONTENT_ROLES or ref in caps:
            continue
        is_heading = isinstance(it, SectionHeaderItem) or (
            isinstance(it, TextItem) and it.label == DocItemLabel.SECTION_HEADER)
        if (is_heading and ref not in pseudo) or (isinstance(it, TextItem) and it.label == DocItemLabel.TITLE):
            continue

        if isinstance(it, TableItem):
            flush()
            view = build_table_view(it, doc)
            if view.is_toc or not view.rows:
                continue
            views[ref] = view
            home = sec_by_id[table_home.get(ref, sec.id)]
            for text, a, b in table_text_chunks(view, TABLE_CHUNK):
                emit(text, home, "table", [ref], view.pages, table_ref=ref, table_rows=[a, b])
        elif isinstance(it, PictureItem):
            desc = picture_description(it)
            if not desc or "Small decorative image" in desc:
                continue
            flush()
            m = re.match(r"^\[([A-Z_]+)\]\s*", desc)
            ftype = m.group(1) if m else ""
            if ftype == "OTHER":
                continue
            body = re.sub(r"\[KV:[^\]]*\]", "", desc[m.end():] if m else desc).strip()
            cap = caption_of(it, doc)
            emit((f"{cap}\n" if cap else "") + f"[{ftype}] {body}", sec, "picture", [ref],
                 [p.page_no for p in it.prov] if it.prov else [], figure_type=ftype)
        elif isinstance(it, FormulaItem) or (isinstance(it, TextItem) and it.label == DocItemLabel.FORMULA):
            if len(it.text.strip()) > 3:
                paras.append((f"$${it.text.strip()}$$", ref, _page_of(it)))
        elif isinstance(it, TextItem):
            t = re.sub(r"\s+", " ", it.text or "").strip()
            if len(t) >= 3:
                paras.append((t, ref, _page_of(it)))
    flush()
    _log.info(f"✂️  {len(chunks)} chunks "
              f"({sum(c.type == 'text' for c in chunks)} text, {sum(c.type == 'table' for c in chunks)} table, "
              f"{sum(c.type == 'picture' for c in chunks)} figure) across {len(sections)} sections")
    return chunks, sections, views


def build_windows(chunks: list[Chunk]) -> list[Window]:
    """Pack consecutive text/figure chunks (same role) into extraction windows; one window per table."""
    windows: list[Window] = []
    cur: list[Chunk] = []

    def close() -> None:
        nonlocal cur
        if cur:
            text = "\n\n".join(f"[{c.id}] ({' > '.join(c.section_path[-2:])}) {c.text}" for c in cur)
            wid = hashlib.sha1((PROMPT_VERSION + text).encode()).hexdigest()[:16]
            windows.append(Window(id=wid, kind="text", chunk_ids=[c.id for c in cur], text=text,
                                  section=" > ".join(cur[0].section_path)))
        cur = []

    tables: dict[str, list[Chunk]] = defaultdict(list)
    for c in chunks:
        if c.type == "table":
            close()
            tables[c.table_ref].append(c)
            continue
        if cur and (c.role != cur[-1].role or sum(len(x.text) for x in cur) + len(c.text) > NER_WINDOW):
            close()
        cur.append(c)
    close()
    for ref, tchunks in tables.items():
        text = "\n".join(c.text for c in tchunks)
        wid = hashlib.sha1((PROMPT_VERSION + "table" + text).encode()).hexdigest()[:16]
        windows.append(Window(id=wid, kind="table", chunk_ids=[c.id for c in tchunks], text=text,
                              section=" > ".join(tchunks[0].section_path), table_ref=ref))
    return windows


# ─────────────────────────────────────────────
# STEP 3 — LLM EXTRACTION
# ─────────────────────────────────────────────
EntityType = Literal["MODEL", "DATASET", "METRIC", "TECHNIQUE", "TASK", "ARCHITECTURE_COMPONENT"]
RelationType = Literal["TRAINED_ON", "EVALUATED_ON", "SCORED_ON", "USES",
                       "HAS_COMPONENT", "PERFORMS", "DERIVED_FROM"]


class XEntity(BaseModel):
    name: str
    type: EntityType


class XRelation(BaseModel):
    source: str
    relation: RelationType
    target: str
    value: str
    dataset: str
    setting: str
    chunk: str


class XResult(BaseModel):
    entities: list[XEntity]
    relations: list[XRelation]


class XColumn(BaseModel):
    index: int
    role: Literal["label", "metric", "dataset_key", "setting_key", "other"]
    metric: str
    dataset: str
    setting: str
    higher_is_better: Literal["yes", "no", "unknown"]


class XTableSchema(BaseModel):
    row_kind: Literal["model", "setting", "dataset", "other"]
    subject_model: str
    table_dataset: str
    columns: list[XColumn]
    entities: list[XEntity]


NER_SYSTEM = (
    "You are a precise information-extraction system for machine-learning papers. "
    "You extract only named entities and relations explicitly stated in the given text. "
    "Prefer precision over recall. Output JSON only."
)

NER_PROMPT = """Paper: {title}
Section: {section}
Known entities from earlier sections (reuse these exact names when the text refers to the same thing):
{known}

TEXT (each passage starts with its id in brackets):
{text}

ENTITY TYPES
- MODEL: a named model or system, including the paper's own (e.g. "GPT-4", "DeepSeek-OCR", "ResNet-50")
- DATASET: a named dataset or benchmark ("ImageNet", "MMLU")
- METRIC: a named evaluation measure ("accuracy", "edit distance", "BLEU", "compression ratio")
- TECHNIQUE: a named method / algorithm / training technique ("RLHF", "LoRA", "contrastive learning")
- TASK: a named problem or task ("document OCR", "visual question answering")
- ARCHITECTURE_COMPONENT: a named part of a model ("MoE decoder", "SAM-base encoder", "16× token compressor")

ENTITY RULES
- Copy names as written, including versions and sizes ("LLaMA-2 7B"). One entry per distinct thing.
- Never extract generic words (model, dataset, encoder, method, performance), figure/table references,
  numbers on their own, author names, years, URLs, hardware or software libraries.

RELATIONS (only when the text states them; source/target must be names from your entities list)
- MODEL TRAINED_ON DATASET
- MODEL EVALUATED_ON DATASET
- MODEL SCORED_ON METRIC — value REQUIRED, copied exactly as printed incl. unit ("97.3%", "0.123");
  dataset = benchmark name if stated; setting = condition if stated ("10× compression", "zero-shot")
- MODEL|ARCHITECTURE_COMPONENT|TECHNIQUE USES TECHNIQUE|ARCHITECTURE_COMPONENT
- MODEL|ARCHITECTURE_COMPONENT HAS_COMPONENT ARCHITECTURE_COMPONENT
- MODEL|TECHNIQUE PERFORMS TASK
- MODEL DERIVED_FROM MODEL — setting = how (fine-tuned, distilled, initialised from)
- chunk = the [chunk_xxxxx] id of the passage that states the relation.
- Use "" for value/dataset/setting when not applicable. Do not invent comparisons."""

TABLE_SYSTEM = (
    "You interpret the structure of result tables from machine-learning papers. "
    "You label what each column means; you never output or change cell values."
)

TABLE_PROMPT = """Paper: {title}
Section: {section}
Known entities: {known}

TABLE
Caption: {caption}
Columns (index: header path from top to bottom):
{columns}
Row labels: {row_labels}
Example rows:
{examples}
Sentences in the paper that refer to this table:
{mentions}

Decide:
- row_kind: "model" if rows are different models/systems (including variants of one model);
  "setting" if rows are configurations / ablations / input conditions of ONE model (then subject_model
  = that model's name, usually from the caption or text); "dataset" if rows are datasets/benchmarks for
  ONE model (subject_model = that model); otherwise "other".
- subject_model: "" unless row_kind is "setting" or "dataset".
- table_dataset: the benchmark/dataset the whole table is evaluated on when the caption or section names
  one (e.g. caption "... using documents from the Fox benchmark" → "Fox"), else "".
- columns: one entry per column index. role "label" for the row-label column; "metric" for columns whose
  cells are measured results (single numbers or "mean ± std"); "dataset_key" / "setting_key" when rows are
  keyed by several columns (e.g. Dataset | Attribute | Method | scores…): the column naming each row's
  dataset/benchmark, or another condition of the row (attribute, split, budget) — blank cells there repeat
  the value above; "other" for descriptive attributes (parameter counts, token budgets, years,
  resolutions) that are not scores. For metric columns give: metric (normalised measure name, e.g.
  "edit distance", "accuracy", "precision"), dataset (benchmark named in the header path or caption, else ""),
  setting (remaining header qualifiers such as "English", "64 vision tokens", "Tiny mode", else ""),
  higher_is_better ("no" for errors/distances/latency, "yes" for accuracy-like, else "unknown"; ↑/↓ marks decide).
- entities: datasets, metrics and models named in the caption, headers or row labels (row labels that are
  models → MODEL)."""


def _known_block(counter: Counter, limit: int = 30) -> str:
    names = [n for n, c in counter.most_common(limit * 2) if c >= 2][:limit]
    return ", ".join(names) if names else "(none yet)"


def extract_text_window(w: Window, llm: LLM, title: str, known: Counter) -> dict:
    prompt = NER_PROMPT.format(title=title, section=w.section, known=_known_block(known), text=w.text)
    res = llm.generate(prompt, system=NER_SYSTEM, schema=XResult, max_tokens=3000)
    return {"kind": "text", "model": res.model, **res.parsed.model_dump()}


def extract_table_window(w: Window, view: TableView, llm: LLM, title: str, known: Counter,
                         full_text: str = "") -> dict:
    cols = "\n".join(f"{i}: {' / '.join(p) if p else '(no header)'}" for i, p in enumerate(view.header_paths))
    lc = view.label_col
    labels = [strip_citations(r[lc]) for r in view.rows if lc < len(r)]
    examples = "\n".join(" | ".join(r) for r in view.rows[:4])
    prompt = TABLE_PROMPT.format(
        title=title, section=w.section, known=_known_block(known, 20),
        caption=view.caption or "(none)", columns=cols,
        row_labels="; ".join(labels[:60]) or "(none)", examples=examples,
        mentions="\n".join(f"- {m}" for m in table_mentions(view, full_text)) or "(none)")
    res = llm.generate(prompt, system=TABLE_SYSTEM, schema=XTableSchema, max_tokens=2500)
    return {"kind": "table", "model": res.model, **res.parsed.model_dump()}


# A results table can group rows under a model: "DeepSeek-OCR (end2end)" over rows Tiny / Small /
# Base / Large / Gundam. Those rows are modes of the grouped model, not models. The group is
# grounded context (it is printed in the table); the parent must also be a MODEL the paper names.
MODE_KEY = "Mode"           # setting part that carries a grouped row's label: "Mode=Tiny"
_GROUP_PAREN = re.compile(r"\s*[(\[]([^()\[\]]*)[)\]]\s*$")
_GROUP_TAIL = re.compile(r"\s+(variants?|modes?|family|series|configurations?|settings?)$", re.IGNORECASE)


def group_parent_candidates(group: str) -> list[str]:
    """Names a row group may stand for: "DeepSeek-OCR (end2end)" → ["DeepSeek-OCR", "end2end"]."""
    g = strip_citations(group or "").strip()
    m = _GROUP_PAREN.search(g)
    out: list[str] = []
    for part in ((g[:m.start()], m.group(1)) if m else (g,)):
        part = _GROUP_TAIL.sub("", part.strip(" :-–—,;")).strip()
        if len(part) >= 2 and part not in out:
            out.append(part)
    return out


def mode_parents(label: str, group: str) -> list[str]:
    """Parent-model candidates for a row label under a group, [] if the row is not a mode candidate.

    A row that already names its group's model ("GPT-4 Turbo" under "GPT-4") is a model of its own."""
    flat = EntityResolver._flatten(label)
    if not flat:
        return []
    cands = group_parent_candidates(group)
    return [] if any(EntityResolver._flatten(c) in flat for c in cands) else cands


def with_setting_part(setting: str, part: str) -> str:
    return "; ".join(x for x in (setting, part) if x)


# A per-row budget column ("Tokens", "Resolution") describes the experiment that produced the row's
# scores, so each score of that row carries it in its setting: "English / overall; Tokens=100".
# Only descriptive ("other") columns whose header names a budget; "Params" or "Pages" are not conditions.
BUDGET_HEADER = re.compile(
    r"\b(?:tokens?|resolution|budget|dpi|pixels?|context(?: window| length)?|(?:train(?:ing)? )?steps|shots?|frames"
    r"|(?:no\.? of |training )?epochs?|iterations?)\b",
    re.IGNORECASE,
)
VALID_PREFIX = "Valid"      # "Valid Tokens=182": the count a cell like "256(182)" holds in brackets
_BRACKETED_COUNT = re.compile(r"^(\d[\d,.]*)\s*\(\s*(\d[\d,.]*)\s*\)$")


def bracket_meaning(view: TableView, name: str) -> str:
    """"valid" when the caption or a footnote says the bracketed number in column `name` is the valid
    count ('the values in parentheses in the "Tokens" column represent valid vision tokens'), else ""."""
    last = name.split()[-1].lower() if name.split() else ""
    for sentence in re.split(r"(?<=[.;])\s+", " ".join([view.caption, *view.footnotes])):
        low = sentence.lower()
        if "parenthes" in low and re.search(r"\bvalid\b", low) and last and last in low:
            return "valid"
    return ""


def budget_parts(name: str, cell: str, meaning: str = "") -> list[str]:
    """Setting parts for one budget cell. `256` → `Tokens=256`. A bracketed pair `256(182)` is split
    into a total and a `Valid Tokens=182` only when the table says what the brackets mean; otherwise
    the cell stays as printed (`Tokens=256(182)`), so total and valid counts are never guessed or
    swapped. A cell with no digit ("-") has no budget."""
    cell = strip_citations(cell or "").strip()
    if not re.search(r"\d", cell):
        return []
    m = _BRACKETED_COUNT.match(cell)
    if m and meaning == "valid":
        return [f"{name}={m.group(1)}", f"{VALID_PREFIX} {name}={m.group(2)}"]
    return [f"{name}={cell}"]


_PACKED_SEP = re.compile(r"\s*/\s*")


def packed_metrics(metric: str) -> list[str]:
    """The metrics of a packed column name (`Recall@1 / Recall@3` → both), or [] when it is one metric:
    fewer than two parts, or a part shorter than two characters (`tokens/s`, `W/T/L tasks`)."""
    names = [n.strip() for n in _PACKED_SEP.split(metric or "")]
    return names if len(names) >= 2 and all(len(n) >= 2 for n in names) else []


def split_packed_cell(metric: str, cell: str) -> list[tuple[str, str]]:
    """A cell holding one value per metric of a packed column: metric `Recall@1 / Recall@3 / nDCG@3`
    and cell `82.6/90.8/87.5` → three (metric, value) pairs (STAIR Table 4). Only when both split
    into the same number (two or more) of parts, every metric part has two or more characters (so
    a unit such as `tokens/s` never splits) and every value part is one numeric result. Otherwise
    [], and the cell stays a merged cell that is skipped."""
    names = packed_metrics(metric)
    values = [v.strip() for v in _PACKED_SEP.split(strip_citations(cell or ""))]
    if not names or len(values) != len(names):
        return []
    if not all(is_numeric_cell(v, allow_scientific=True) and len(numeric_tokens(v)) == 1 for v in values):
        return []
    return list(zip(names, values))


_NOTED_CELL = re.compile(r"(?P<value>[^()]+?)\s*\((?P<note>[^()]*)\)")
# A note that annotates the value instead of being a second result: a ratio ("6×", "×6", "6x faster"),
# a signed change ("+5.7", "-1.2%", "↑3"), or words only ("best"). An unsigned number ("(4.5)") is not
# one: it may be a spread, a second split or another metric, so that cell stays merged and skipped.
_CELL_ANNOTATION = re.compile(
    r"\d+(?:[.,]\d+)?\s*[×x](?:\s+[A-Za-z]+)*|[×x]\s*\d+(?:[.,]\d+)?"
    r"|[+\-−–↑↓]\s*\d+(?:[.,]\d+)*\s*%?(?:\s*pp)?|[A-Za-z][A-Za-z .'-]*"
)


def noted_cell_value(cell: str) -> str:
    """The result of a cell that prints one value and a note on it: `48.1 (6×)` → `48.1` (Paper2Video
    Table 3, a 6× speed-up), `82.6 (+5.7)` → `82.6`. '' unless the note is an annotation
    (`_CELL_ANNOTATION`) and the rest is one numeric result."""
    m = _NOTED_CELL.fullmatch(strip_citations(cell or "").strip())
    if not m or not _CELL_ANNOTATION.fullmatch(m.group("note").strip()):
        return ""
    value = m.group("value").strip()
    if is_numeric_cell(value, allow_scientific=True) and numeric_tokens(value):
        return value
    return ""


_UNIT_WORD = (r"(?:%|\$|€|×|x|pp|pts|points|USD|[KMBGT]|[KMGT]?B|[mµn]?s|secs?|seconds?|mins?\.?|minutes?"
              r"|h|hrs?|hours?|days?|[KMGTP]?FLOPs?|tokens?|imgs?|images?|fps|dB|W|kWh)")
# the bracket closes the header (or a " / " level of it): "MNLI(m)-100" names a split, not metres
_HEADER_UNIT = re.compile(rf"\(\s*({_UNIT_WORD}(?:\s*/\s*{_UNIT_WORD})*)\s*\)(?=\s*[↑↓⇑⇓]?\s*(?:$|\s/\s))", re.IGNORECASE)


def header_unit(header: str) -> str:
    """The unit a column header prints in brackets: "Time (min.)↓" → "min.", "Token (K)" → "K",
    "Avg. Duration(s)" → "s", "Speed (tokens/s)" → "tokens/s". '' when there is none, or the bracket
    holds something else ("Acc (val)", "Top-1 (%)" → "%"). The last unit-like bracket wins."""
    found = _HEADER_UNIT.findall(header or "")
    return found[-1].strip() if found else ""


# A column that names each row's metric ("Evaluation Metric | Score": Salt review Table 8, where one study
# reports IoU, another accuracy). Its cell, not the score column's header, is the row's metric.
_METRIC_NAME_HEADER = re.compile(r"^\s*(?:evaluation\s+|performance\s+)?(?:metrics?|measures?)(?:\s+used)?\s*$",
                                 re.IGNORECASE)
_LIST_SEP = re.compile(r"\s*[,;]\s*|\s+and\s+", re.IGNORECASE)
_LOWER_BETTER = re.compile(r"error|loss|distance|latency|time|rmse|mae|mse|wer|cer|perplexity|\bfid\b", re.IGNORECASE)


def metric_name_column(cols: dict, view: TableView, lc: int) -> Optional[int]:
    """The column that names each row's metric, when the table has one ("Evaluation Metric") and
    exactly one score column; None otherwise."""
    if sum(1 for c in cols.values() if c["role"] == "metric" and c.get("metric")) != 1:
        return None
    found = [i for i, c in cols.items() if c["role"] != "metric" and i != lc and i < len(view.header_paths)
             and _METRIC_NAME_HEADER.match(" ".join(view.header_paths[i]))]
    return found[0] if len(found) == 1 else None


def row_metric_scores(names_cell: str, value_cell: str) -> list[tuple[str, str]]:
    """(metric, value) pairs from a metric-name cell and its score cell: "IoU/mAP" | "91.59" → one pair;
    "IoU, Dice" | "0.8993, 0.9274" → two. A line-break hyphen ("Ac- curacy") is joined. [] when the
    counts differ or a value is not one numeric result."""
    names = [n for n in _LIST_SEP.split(re.sub(r"(\w)- (\w)", r"\1\2", strip_citations(names_cell or "")).strip()) if n]
    values = [v for v in re.split(r"\s*[,;]\s*", strip_citations(value_cell or "").strip()) if v]
    if not names or len(names) != len(values):
        return []
    if not all(is_numeric_cell(v, allow_scientific=True) and len(numeric_tokens(v)) == 1 for v in values):
        return []
    return list(zip(names, values))


def subject_in_key(subject: str, view: TableView, keys: list[int]) -> bool:
    """The table's subject model is one value of a key column (`keys`) that holds two or more distinct
    values (a block label printed once per block: "GPT-6-astra" over its harnesses, then "Claude Opus 5.5")."""
    want = EntityResolver._flatten(clean_surface(subject or ""))
    if not want:
        return False
    for j in keys:
        values = {EntityResolver._flatten(clean_surface(strip_citations(r[j])))
                  for r in view.rows if j < len(r) and r[j].strip()}
        if len(values) >= 2 and want in values:
            return True
    return False


def metric_grounded(resolver: EntityResolver, metric: str, text: str) -> bool:
    """`resolver.grounded`, also in the other number of the metric's last word: a caption reporting "the
    accuracies" grounds "accuracy" (ViT Table 2, whose columns otherwise fell back to model names)."""
    forms = [metric]
    if re.search(r"[^aeiou]y$", metric, re.IGNORECASE):
        forms.append(metric[:-1] + "ies")
    elif metric.lower().endswith("ies"):
        forms.append(metric[:-3] + "y")
    elif metric.lower().endswith("s"):
        forms.append(metric[:-1])
    else:
        forms.append(metric + "s")
    return any(resolver.grounded(f, text) for f in forms)


def table_relations(schema: dict, view: TableView, chunks_by_table: list[Chunk]) -> list[dict]:
    """Deterministically turn a typed table into SCORED_ON / EVALUATED_ON relations."""
    def chunk_for_row(i: int) -> str:
        for c in chunks_by_table:
            if c.table_rows and c.table_rows[0] <= i < c.table_rows[1]:
                return c.id
        return chunks_by_table[0].id if chunks_by_table else ""

    cols = {c["index"]: c for c in schema.get("columns", []) if 0 <= c.get("index", -1) < len(view.header_paths)}
    metric_cols = [c for c in cols.values() if c["role"] == "metric" and c.get("metric")]
    label_cols = [i for i, c in cols.items() if c["role"] == "label"]
    lc = label_cols[0] if label_cols else view.label_col
    # Rows keyed by several columns: "ADULT | GENDER | Ours - det. | 21.45 ± 0.07".
    # Key cells are often printed once per block, so blanks repeat the value above.
    dataset_keys = sorted(i for i, c in cols.items() if c["role"] == "dataset_key" and i != lc)
    setting_keys = sorted(i for i, c in cols.items()
                          if (c["role"] == "setting_key" or c["role"] == "label") and i != lc)
    budget_cols = [i for i, c in sorted(cols.items())
                   if c["role"] == "other" and i != lc and i < len(view.header_paths)
                   and BUDGET_HEADER.search(" ".join(view.header_paths[i]))]
    budget_names = {i: " ".join(view.header_paths[i]) for i in budget_cols}
    budget_meaning = {i: bracket_meaning(view, budget_names[i]) for i in budget_cols}
    carried: dict[int, str] = {}
    kind, subject = schema.get("row_kind", "other"), (schema.get("subject_model") or "").strip()
    table_dataset = (schema.get("table_dataset") or "").strip()
    label_header = " / ".join(view.header_paths[lc]) if lc < len(view.header_paths) else ""
    rels: list[dict] = []
    if kind == "other" or not metric_cols:
        return rels

    def header(j: int) -> str:
        return " / ".join(view.header_paths[j]) if j < len(view.header_paths) and view.header_paths[j] else ""

    name_col = metric_name_column(cols, view, lc)
    if kind == "setting" and label_cols and subject_in_key(subject, view, [j for j in setting_keys if j < lc]):
        # "Rows are settings of ONE model" is false when that model is one value of an outer block key
        # that names others too (freehand Table 2: subject GPT-6-astra, Model column GPT-6-astra / Claude
        # Opus 5.5 / Gemini 4 Carbon, left of the Harness labels). The labels are what each block compares:
        # model rows, with the block key a setting, so the Claude Opus rows no longer sit on GPT-6-astra.
        kind = "model"

    # In a configuration/ablation table ("setting" rows) a blank key cell right of the row label means
    # "same as the base row" (Attention Is All You Need, Table 3), not "same as the row above", so those
    # keys are carried down only in model/dataset tables. A key column left of the label is an outer
    # block label printed once per block (freehand Table 2: Benchmark │ Model │ Harness) and is carried
    # down in every table; in a setting table it joins the row's own keys as "Model=Claude Opus 5.5".
    outer = [j for j in setting_keys if j < lc] if kind == "setting" else []

    def key_text(j: int, text: str) -> str:
        return f"{header(j)}={text}" if header(j) else text

    for i, row in enumerate(view.rows):
        carry = dataset_keys + (setting_keys if kind != "setting" else outer)
        for j in carry:
            if j < len(row) and row[j]:
                carried[j] = strip_citations(row[j])
        key_dataset = "; ".join(carried[j] for j in dataset_keys if carried.get(j))
        key_setting = "; ".join(carried[j] for j in setting_keys if carried.get(j) and j not in outer)
        label = strip_citations(row[lc]) if lc < len(row) else ""
        inner_keys = [key_text(j, strip_citations(row[j]))
                      for j in setting_keys if j not in outer and j < len(row) and row[j]]
        own_keys = "; ".join([key_text(j, carried[j]) for j in outer if carried.get(j)] + inner_keys)
        if not label and not (kind == "setting" and inner_keys):
            continue
        if kind == "model":
            model, row_setting, row_dataset = label, "", ""
        elif kind == "setting":
            # keep the label column's meaning: "Text Tokens 600-700", not just "600-700";
            # an unlabelled ablation row is identified by the values it changes
            named = (f"{label_header} {label}" if label_header and label_header not in label else label) if label else ""
            row_setting = "; ".join(x for x in (named, own_keys) if x)
            model, row_dataset = subject, ""
        else:  # dataset rows
            model, row_setting, row_dataset = subject, "", label
        if not model:
            continue
        group = view.row_groups[i] if i < len(view.row_groups) else ""
        cid = chunk_for_row(i)
        budget = [p for j in budget_cols
                  for p in budget_parts(budget_names[j], row[j] if j < len(row) else "", budget_meaning[j])]
        # A candidate mode row keeps its label as the source until `assemble` confirms the parent.
        mode = {"mode": label, "mode_parents": mode_parents(label, group)} if kind == "model" else {}
        if not mode.get("mode_parents"):
            mode = {}
        for col in metric_cols:
            j = col["index"]
            val = row[j] if j < len(row) else ""
            hib = col.get("higher_is_better", "unknown")
            if name_col is not None:  # each row names its own metric(s)
                scores = row_metric_scores(row[name_col] if name_col < len(row) else "", val)
            elif is_numeric_cell(val, allow_scientific=True) and numeric_tokens(val):
                scores = [(col["metric"], val)]
            elif noted := noted_cell_value(val):   # "48.1 (6×)": the value, without its note
                scores = [(col["metric"], noted)]
            else:                   # empty, '-', or values merged in one cell: kept only when packed per metric
                scores = split_packed_cell(col["metric"], val)
            if not scores:
                continue
            setting = "; ".join(s for s in (col.get("setting", ""), row_setting, *budget, key_setting) if s)
            dataset = col.get("dataset") or row_dataset or key_dataset or table_dataset
            for metric, value in scores:
                rels.append({"source": model, "relation": "SCORED_ON", "target": metric,
                             "value": value, "dataset": dataset, "setting": setting, "chunk": cid,
                             "source_kind": "table",
                             "higher_is_better": "no" if name_col is not None and _LOWER_BETTER.search(metric) else hib,
                             "group": group, "table": view.label or view.ref,
                             "caption": " ".join((view.caption or "").split())[:CAPTION_CHARS],
                             "unit": header_unit(header(j)),
                             "row_setting": "; ".join(budget), **mode})
            if dataset:
                rels.append({"source": model, "relation": "EVALUATED_ON", "target": dataset,
                             "value": "", "dataset": "", "setting": "", "chunk": cid, "source_kind": "table",
                             **mode})
    return rels


# ─────────────────────────────────────────────
# STEP 3b — GLiNER (local, recall booster)
# ─────────────────────────────────────────────
GLINER_LABELS = {
    "machine learning model": "MODEL", "dataset or benchmark": "DATASET",
    "evaluation metric": "METRIC", "machine learning technique": "TECHNIQUE",
    "machine learning task": "TASK", "neural network component": "ARCHITECTURE_COMPONENT",
}
_gliner = None
GLINER_DIR = Path(__file__).resolve().parent / "models" / "gliner_small"
GLINER_BACKBONE_DIR = Path(__file__).resolve().parent / "models" / "gliner_backbone"
GLINER_STATUS = "not loaded"


def setup_gliner() -> None:
    """
    One-time, needs network: make models/gliner_small self-contained.

    gliner_small only ships its span-head weights. Its encoder config and tokenizer
    are looked up by name (microsoft/deberta-v3-small) in the HF cache, and with
    HF_HUB_OFFLINE=1 an empty cache means GLiNER cannot load. Save both next to the
    model and point gliner_config.json at that folder.
        HF_HUB_OFFLINE=0 python kg_v2.py --setup-gliner
    """
    from transformers import AutoConfig, AutoTokenizer
    cfg_path = GLINER_DIR / "gliner_config.json"
    cfg = json.loads(cfg_path.read_text())
    name = cfg.get("model_name_hub") or cfg["model_name"]
    GLINER_BACKBONE_DIR.mkdir(parents=True, exist_ok=True)
    AutoTokenizer.from_pretrained(name).save_pretrained(GLINER_BACKBONE_DIR)
    AutoConfig.from_pretrained(name).save_pretrained(GLINER_BACKBONE_DIR)
    cfg["model_name_hub"] = name
    cfg["model_name"] = "../gliner_backbone"
    cfg_path.write_text(json.dumps(cfg, indent=2))
    print(f"✅ GLiNER backbone {name} saved to {GLINER_BACKBONE_DIR}; {cfg_path} now points there")


def load_gliner_local(model_dir: Optional[Path] = None, backbone_dir: Optional[Path] = None):
    """Load a relocated tree offline without rewriting its cached configuration."""
    model_dir = Path(model_dir or os.environ.get("GLINER_MODEL_DIR") or GLINER_DIR).resolve()
    config_path = model_dir / "gliner_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"GLiNER config missing in {model_dir}; set GLINER_MODEL_DIR")
    if not any((model_dir / name).is_file() for name in ("model.safetensors", "pytorch_model.bin")):
        raise FileNotFoundError(f"GLiNER weights missing in {model_dir}; set GLINER_MODEL_DIR to a complete model")
    config = json.loads(config_path.read_text())
    explicit = backbone_dir or os.environ.get("GLINER_BACKBONE_DIR")
    configured = Path(config.get("model_name", ""))
    candidates = ([Path(explicit)] if explicit else
                  [model_dir / "gliner_backbone", model_dir.parent / "gliner_backbone",
                   model_dir / configured if not configured.is_absolute() else configured])
    backbone = next((p.resolve() for p in candidates if (p / "config.json").is_file()
                     and (p / "tokenizer_config.json").is_file()
                     and any((p / f).is_file() for f in ("tokenizer.json", "spm.model", "vocab.txt"))), None)
    if backbone is None:
        raise FileNotFoundError("GLiNER backbone config/tokenizer missing; place gliner_backbone beside the model "
                                "or set GLINER_BACKBONE_DIR to its local directory")
    config["model_name"] = str(backbone)
    from gliner import GLiNER

    # GLiNER reads its config from disk and offers no backbone-path override. A temporary
    # config plus links to existing assets avoids changing a shared/downloaded model cache.
    with tempfile.TemporaryDirectory(prefix="cognisynth-gliner-") as temporary:
        local = Path(temporary)
        for asset in model_dir.iterdir():
            if asset.name != "gliner_config.json":
                (local / asset.name).symlink_to(asset, target_is_directory=asset.is_dir())
        (local / "gliner_config.json").write_text(json.dumps(config))
        return GLiNER.from_pretrained(str(local), local_files_only=True)


def gliner_extract(text: str) -> list[tuple[str, str]]:
    global _gliner, GLINER_STATUS
    if _gliner is None:
        try:
            _gliner = load_gliner_local()
            GLINER_STATUS = "enabled"
        except Exception as e:
            # Loud: without GLiNER the graph silently loses the second entity source.
            GLINER_STATUS = f"DISABLED ({str(e)[:120]})"
            _log.error(f"❌ GLiNER could not load ({e}).\n"
                       f"   Run once with network:  HF_HUB_OFFLINE=0 python kg_v2.py --setup-gliner\n"
                       f"   Continuing WITHOUT GLiNER (or pass --no-gliner to silence this).")
            progress.warning("GLiNER could not load; entities come from the LLM only")
            _gliner = False
    if not _gliner:
        return []
    try:
        ents = _gliner.predict_entities(text[:1500], labels=list(GLINER_LABELS), threshold=0.5)
        return [(e["text"], GLINER_LABELS[e["label"]]) for e in ents]
    except Exception as e:
        _log.debug(f"GLiNER failed: {e}")
        return []


# ─────────────────────────────────────────────
# STEP 4 — ENTITY RESOLUTION
# ─────────────────────────────────────────────
_STOP = {"of", "and", "for", "the", "in", "on", "a", "an", "to", "with", "via", "by"}
_ACRONYM_RE = re.compile(
    r"((?:[A-Za-z][\w'’\-]*[\s\-]+){0,7}[A-Za-z][\w'’\-]*)\s*\(\s*([A-Z][A-Za-z0-9\-]{1,9}s?)\s*\)")


def clean_surface(name: str) -> str:
    n = strip_citations(name or "")
    n = re.sub(r"\(\s*[A-Z][a-z]+ et al\.?,? \d{4}\s*\)", "", n)
    n = n.strip().strip(".,;:'\"`")
    n = re.sub(r"'s$|’s$", "", n)
    n = re.sub(r"^(the|our|a|an)\s+", "", n, flags=re.IGNORECASE)
    # "Vision Transformer (ViT) encoder" → "Vision Transformer encoder" (the acronym
    # is linked back through the paper-wide acronym map during resolution). Only an acronym
    # *of the words before it* goes: "RoBlarge (LoRA)" and "RoBlarge (FT)" are different
    # table rows (LoRA Table 2), not "RoBlarge" spelled out.
    no_acr = _ACRONYM_PAREN.sub(
        lambda m: "" if _spells_acronym(n[:m.start()], m.group(1)) else m.group(0), _SELF_TAG.sub("", n)
    ).strip()
    if no_acr and no_acr != n and re.search(r"[A-Za-z]{3}", no_acr):
        n = no_acr
    return re.sub(r"\s+", " ", n).strip()


# "(Ours)", "(proposed)": the authors marking their own row, not part of its name
_SELF_TAG = re.compile(r"\s*\(\s*(?:ours|our method|our model|proposed|this work)\s*\)", re.IGNORECASE)
_ACRONYM_PAREN = re.compile(r"\s*\(\s*([A-Z][A-Za-z0-9\-]{1,9}s?)\s*\)")


def abbreviated_in(name: str, text: str) -> bool:
    """True when `text` prints an abbreviation that spells `name`: a table header "NQ  TQA  WQ  CT"
    grounds "Natural Questions", "TriviaQA", "WebQuestions" and "CuratedTrec" (RAG Table 6). Words
    split on spaces, hyphens and case changes; the abbreviation needs 2+ capitals and stands alone."""
    words = re.findall(r"[A-Z]{2,}(?![a-z])|[A-Z]?[a-z]+|\d+", name)
    if len(words) < 2:
        return False
    return any(_acronym_matches(words, re.sub(r"[^A-Za-z0-9]", "", tok))
               for tok in set(re.findall(r"(?<![\w-])[A-Z][A-Za-z0-9]*[A-Z][A-Za-z0-9]*(?![\w-])", text))
               if len(tok) <= 8)


def _spells_acronym(before: str, acr: str) -> bool:
    """True when `acr` abbreviates the last words of `before` ("Vision Transformer" + "ViT",
    "Low-Rank Adaptation" + "LoRA"), as `mine_acronyms` pairs them."""
    acr = re.sub(r"s$", "", acr) if acr.endswith("s") and acr[:-1].isupper() else acr
    letters = "".join(ch for ch in acr if ch.isalpha())
    words = [w for w in re.split(r"[\s\-]+", before.strip()) if w][-(len(letters) + 3):]
    return bool(letters) and any(
        words[k].lower() not in _STOP and _acronym_matches(words[k:], letters) for k in range(len(words))
    )


def norm_key(name: str, etype: str = "") -> str:
    n = clean_surface(name)
    if etype == "MODEL":
        stripped = _GENERIC_MODEL_SUFFIX.sub("", n)
        if len(stripped) >= 2:
            n = stripped
    k = n.lower()
    if etype in ("TECHNIQUE", "TASK", "ARCHITECTURE_COMPONENT"):
        words = k.split()
        if words and len(words[-1]) > 4 and words[-1].endswith("s") \
                and not words[-1].endswith(("ss", "us", "is")):
            words[-1] = words[-1][:-1]
        k = " ".join(words)
    k = _FOOTNOTE_MARK.sub(lambda m: "".join(_MARK_WORDS[ch] for ch in m.group(1) if ch in _MARK_WORDS), k)
    return re.sub(r"[^\w]", "", re.sub(r"[\s\-_]+", "", k))


# A trailing footnote marker names a different row: "PaperTalkGPT4.1 ∗" (the simple version,
# Paper2Video Table 2) is not "PaperTalkGPT4.1", and "RoBlarge (LoRA)†" (the restricted
# setup, LoRA Table 2) is not "RoBlarge (LoRA)". The key keeps the marker as a word.
_MARK_WORDS = {"*": "ast", "∗": "ast", "⋆": "ast", "†": "dag", "‡": "ddag", "§": "sect"}
_FOOTNOTE_MARK = re.compile(r"\s*([*∗⋆†‡§]+)\s*$")


def _digits(s: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\d+", s))


def is_noise(name: str) -> bool:
    n = clean_surface(name).lower()
    if len(n) < 2 or n in GENERIC_BLACKLIST:
        return True
    return any(p.search(n) for p in BLACKLIST_PATTERNS)


def _acronym_matches(words: list[str], acr: str) -> bool:
    acr = acr.lower()

    def go(wi: int, ai: int) -> bool:
        if ai == len(acr):
            return wi == len(words)
        if wi == len(words):
            return False
        w = words[wi].lower()
        if w in _STOP and go(wi + 1, ai):
            return True
        if not w or w[0] != acr[ai]:
            return False
        j, pos = ai + 1, 1
        if go(wi + 1, j):
            return True
        while j < len(acr):
            pos = w.find(acr[j], pos)
            if pos < 0:
                return False
            j, pos = j + 1, pos + 1
            if go(wi + 1, j):
                return True
        return False

    return go(0, 0)


def mine_acronyms(full_text: str) -> dict[str, str]:
    """'Mixture-of-Experts (MoE)' → {'MoE': 'Mixture-of-Experts', ...} (short surface → long form)."""
    pairs: dict[str, str] = {}
    for m in _ACRONYM_RE.finditer(full_text):
        long_raw, short = m.group(1), m.group(2)
        acr = re.sub(r"s$", "", short) if short.endswith("s") and short[:-1].isupper() else short
        letters = "".join(ch for ch in acr if ch.isalpha())
        words = [w for w in re.split(r"[\s\-]+", long_raw) if w]
        for k in range(len(words)):         # shortest suffix of the left context that matches
            cand = words[k:]
            if cand[0].lower() in _STOP:
                continue
            if len(cand) <= len(letters) + 3 and _acronym_matches(cand, letters):
                long_form = " ".join(cand) if " " in long_raw else "-".join(cand)
                long_form = long_raw[long_raw.find(cand[0]):] if cand[0] in long_raw else long_form
                pairs[acr] = long_form.strip()
                break
    return pairs


@dataclass
class EntityRecord:
    key: str
    surfaces: Counter = field(default_factory=Counter)
    type_votes: Counter = field(default_factory=Counter)
    chunks: set = field(default_factory=set)
    sources: set = field(default_factory=set)


class EntityResolver:
    def __init__(self, full_text: str):
        self.full_text = full_text
        self.full_lower = full_text.lower()
        self.records: dict[str, EntityRecord] = {}
        self.parent: dict[str, str] = {}
        self.rejected = Counter()
        self.rejected_samples: dict[str, list[str]] = defaultdict(list)
        self.acronyms = mine_acronyms(full_text)
        self._norm_text = self._flatten(full_text)
        self._apart: list[set[str]] = []  # keys one table prints as different rows

    def note_table_rows(self, labels: list[str]) -> None:
        """Row labels of one table: names it prints as separate rows are different things, however alike
        (ResNet50 and ResNeXt50, fuzzy ratio 94), so the fuzzy merge never joins them."""
        keys = {norm_key(label, t) for label in labels if label.strip() for t in ("", "MODEL", "TECHNIQUE")}
        if len(keys) > 1:
            self._apart.append(keys)

    def printed_apart(self, a: str, b: str) -> bool:
        return any(a in keys and b in keys for keys in self._apart)

    @staticmethod
    def _flatten(s: str) -> str:
        return re.sub(r"[\s\-_]+", "", s.lower())

    # union-find
    def find(self, k: str) -> str:
        while self.parent.get(k, k) != k:
            self.parent[k] = self.parent.get(self.parent[k], self.parent[k])
            k = self.parent[k]
        return k

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def grounded(self, surface: str, source_text: str) -> bool:
        flat = self._flatten(source_text)
        forms = {strip_citations(surface), clean_surface(surface)}
        return any(self._flatten(f) and self._flatten(f) in flat for f in forms)

    def _reject(self, reason: str, name: str) -> None:
        self.rejected[reason] += 1
        if len(self.rejected_samples[reason]) < 20 and name not in self.rejected_samples[reason]:
            self.rejected_samples[reason].append(name)

    def add(self, surface: str, etype: str, weight: float, chunk_ids: list[str], source: str,
            source_text: str) -> Optional[str]:
        raw = surface or ""
        surface = clean_surface(raw)
        if is_noise(surface):
            self._reject("noise", raw)
            return None
        if etype not in ENTITY_TYPES:
            self._reject("bad_type", raw)
            return None
        if not self.grounded(raw, source_text):
            self._reject("ungrounded", raw)
            return None
        key = norm_key(surface, etype)
        if not key:
            return None
        rec = self.records.setdefault(key, EntityRecord(key))
        self.parent.setdefault(key, key)
        rec.surfaces[surface] += 1
        rec.type_votes[etype] += weight
        prior = TYPE_PRIORS.get(key)
        if prior:
            rec.type_votes[prior] += 3
        rec.chunks.update(chunk_ids)
        rec.sources.add(source)
        return key

    def lookup(self, surface: str) -> Optional[str]:
        for et in ("", "MODEL", "TECHNIQUE"):     # keys differ by type-specific normalisation
            k = norm_key(surface, et)
            if k in self.records:
                return self.find(k)
        return None

    def known_model(self, candidates: list[str]) -> Optional[str]:
        """The surface of the first candidate that is already a MODEL entity of this paper."""
        for cand in candidates:
            k = self.lookup(clean_surface(cand))
            rec = self.records.get(k) if k else None
            if rec and rec.type_votes.most_common(1)[0][0] == "MODEL":
                return rec.surfaces.most_common(1)[0][0]
        return None

    def resolve(self) -> None:
        """Merge acronym/long-form pairs and near-duplicate keys."""
        def keys_for(surface: str) -> list[str]:
            return [k for k in {norm_key(surface, t) for t in ("", "MODEL", "TECHNIQUE")} if k in self.records]

        for short, long_form in self.acronyms.items():
            for sk in keys_for(short):
                for lk in keys_for(long_form):
                    self.union(lk, sk)
        # composite names: "ViT encoder" ≡ "Vision Transformer encoder"
        for key, rec in list(self.records.items()):
            for surface in list(rec.surfaces):
                for short, long_form in self.acronyms.items():
                    if re.search(rf"(?<![\w-]){re.escape(short)}(?![\w-])", surface) and surface != short:
                        variant = re.sub(rf"(?<![\w-]){re.escape(short)}(?![\w-])", long_form, surface)
                        for vk in keys_for(variant):
                            self.union(vk, key)
        try:
            from rapidfuzz import fuzz
        except ImportError:
            return
        keys = sorted(self.records, key=len)
        for i, a in enumerate(keys):
            if len(a) < 6:
                continue
            for b in keys[i + 1:]:
                if len(b) - len(a) > 4:
                    break
                if _digits(a) != _digits(b) or self.find(a) == self.find(b):
                    continue
                ta = self.records[a].type_votes.most_common(1)[0][0]
                tb = self.records[b].type_votes.most_common(1)[0][0]
                if ta == tb and fuzz.ratio(a, b) >= 93 and not self.printed_apart(a, b):
                    self.union(a, b)

    def finalize(self) -> dict[str, dict]:
        """Return canonical entities keyed by root key."""
        groups: dict[str, list[EntityRecord]] = defaultdict(list)
        for k, rec in self.records.items():
            groups[self.find(k)].append(rec)
        out: dict[str, dict] = {}
        for root, recs in groups.items():
            surfaces, votes, chunks, sources = Counter(), Counter(), set(), set()
            for r in recs:
                surfaces.update(r.surfaces)
                votes.update(r.type_votes)
                chunks |= r.chunks
                sources |= r.sources
            if sources == {"gliner"}:
                occurrences = sum(self.full_lower.count(s.lower()) for s in surfaces)
                if occurrences < 2:
                    self.rejected["gliner_singleton"] += 1
                    continue
            # Display name: the surface form the paper itself uses most often.
            display = max(surfaces, key=lambda s: (self.full_text.count(s), surfaces[s], len(s)))
            out[root] = {
                "name": display, "type": votes.most_common(1)[0][0],
                "aliases": sorted(set(surfaces) - {display}),
                "chunks": sorted(chunks), "sources": sorted(sources),
                "type_votes": dict(votes),
            }
        # Display names must be unique (Entity.name is the Neo4j key).
        seen: dict[str, str] = {}
        for root, e in list(out.items()):
            if e["name"] in seen:
                other = out[seen[e["name"]]]
                other["aliases"] = sorted(set(other["aliases"]) | set(e["aliases"]))
                other["chunks"] = sorted(set(other["chunks"]) | set(e["chunks"]))
                del out[root]
                self.parent[root] = seen[e["name"]]
            else:
                seen[e["name"]] = root
        return out


# ─────────────────────────────────────────────
# STEP 5 — ASSEMBLE GRAPH PAYLOAD
# ─────────────────────────────────────────────
def attribute_modes(raw_rels: list[dict], resolver: EntityResolver) -> set[str]:
    """Re-point candidate mode rows (`mode_parents`, from `table_relations`) at their parent model.

    A row is a mode when one of its group's names is a MODEL the paper names. Its relations then
    start at that model, and SCORED_ON keeps the row's label in the setting (`Mode=Tiny`), so the
    modes stay separate edges. Without a known parent the row is left alone: a bare "Tiny" is
    noise as before. Returns the flattened labels that became modes."""
    done: set[str] = set()
    parents: dict[tuple, Optional[str]] = {}
    for r in raw_rels:
        cands, label = r.pop("mode_parents", None), r.pop("mode", "")
        if not cands:
            continue
        key = tuple(cands)
        if key not in parents:
            parents[key] = resolver.known_model(cands)
        parent = parents[key]
        if not parent:
            continue
        r["source"] = parent
        if r["relation"] == "SCORED_ON":
            part = f"{MODE_KEY}={label}"
            r["setting"] = with_setting_part(r.get("setting", ""), part)
            r["row_setting"] = with_setting_part(r.get("row_setting", ""), part)
        done.add(EntityResolver._flatten(clean_surface(label)))
    return done


def _score_source(r: dict, text: str, resolver: EntityResolver) -> bool:
    """Conservative sentence-local support for an LLM score, including its spread/unit."""
    candidate = parse_result_quantity(r.get("value") or "")
    if candidate is None:
        return False
    expected = (candidate.mean, candidate.spread, candidate.unit)
    # Semicolon-separated table-style rows and prose sentences are independent evidence units.
    text = join_digit_groups(text)
    units = re.split(r"\n|(?<=[.!?])\s+(?=[A-Z])|;|(?<!\d),(?!\d)|\b(?:and|while|but|whereas|versus|vs\.?)\b", text)
    for sentence in units:
        names = [r["source"], r["target"], r.get("dataset", "")]
        def named(name, source=sentence):
            words = re.findall(r"\w+", clean_surface(name))
            return bool(words) and re.search(r"(?<!\w)" + r"[\W_]*".join(map(re.escape, words)) + r"(?!\w)", source, re.I)
        if not all(not name or (resolver.grounded(name, sentence) and named(name)) for name in names):
            continue
        # Preserve every stated setting term. Normalise punctuation, not numbers or conditions.
        terms = re.findall(r"[\w]+", (r.get("setting") or "").lower())
        available = re.findall(r"[\w]+", sentence.lower())
        if any(term not in available for term in terms):
            continue
        found_quantities = [(q.mean, q.spread, q.unit) for q in result_quantities_in_text(sentence)]
        # Multiple different results in one clause have no reliable model/metric binding.
        setting_quantities = {(q.mean, q.spread, q.unit) for q in result_quantities_in_text(r.get("setting") or "")}
        compatible = [q for q in found_quantities if q not in setting_quantities]
        if compatible and all(q == expected for q in compatible):
            return True
    return False


def assemble(chunks: list[Chunk], windows: list[Window], extractions: dict[str, dict],
             views: dict[str, TableView], gliner_hits: dict[str, list[tuple[str, str]]],
             full_text: str) -> tuple[dict[str, dict], list[dict], Counter]:
    chunk_by_id = {c.id: c for c in chunks}
    prose_text = "\n".join(c.text for c in chunks if c.type == "text")
    resolver = EntityResolver(full_text)
    for view in views.values():
        resolver.note_table_rows([strip_citations(r[view.label_col]) for r in view.rows if view.label_col < len(r)])
    raw_rels: list[dict] = []
    source_rejected = Counter()
    deferred: list[tuple] = []      # table entities named like a candidate mode row, added after the parents

    for w in windows:
        ex = extractions.get(w.id)
        if not ex:
            continue
        if ex["kind"] == "text":
            for e in ex.get("entities", []):
                resolver.add(e["name"], e["type"], 1.0, w.chunk_ids, "llm", w.text)
            for r in ex.get("relations", []):
                candidates = [cid for cid in w.chunk_ids if cid in chunk_by_id]
                proposed = r.get("chunk")
                if proposed in candidates:
                    candidates.remove(proposed)
                    candidates.insert(0, proposed)
                if r["relation"] == "SCORED_ON":
                    cid = next((cid for cid in candidates if _score_source(r, chunk_by_id[cid].text, resolver)), None)
                    if cid is None:
                        source_rejected["scored_on_unsupported_source"] += 1
                        source_rejected["scored_on_ungrounded_value"] += 1
                        resolver.rejected_samples["scored_on_unsupported_source"].append(
                            f"{r['source']} {r['target']}={r.get('value', '')}: no supporting sentence in window {w.id}")
                        continue
                else:
                    cid = next((cid for cid in candidates if all(
                        resolver.grounded(r[end], chunk_by_id[cid].text) for end in ("source", "target"))), None)
                    if cid is None:
                        source_rejected["rel_unsupported_source"] += 1
                        source_rejected["rel_unresolved"] += 1
                        resolver.rejected_samples["rel_unresolved"].append(f"{r['source']} {r['relation']} {r['target']}")
                        continue
                raw_rels.append({**r, "chunk": cid, "source_kind": "text", "_window_text": chunk_by_id[cid].text})
        else:
            view = views.get(w.table_ref)
            if view is None:
                continue
            mode_names = set()
            if ex.get("row_kind") == "model":
                mode_names = {EntityResolver._flatten(clean_surface(r[view.label_col]))
                              for r, g in zip(view.rows, view.row_groups)
                              if view.label_col < len(r) and mode_parents(clean_surface(r[view.label_col]), g)}
            for e in ex.get("entities", []):
                if EntityResolver._flatten(clean_surface(e["name"])) in mode_names:
                    deferred.append((e, w))
                    continue
                resolver.add(e["name"], e["type"], 1.0, w.chunk_ids, "llm-table", w.text)
            subject = (ex.get("subject_model") or "").strip()
            if subject:
                resolver.add(subject, "MODEL", 1.0, w.chunk_ids, "llm-table", full_text)
            # Column labels are the LLM's *interpretation* ("edit distance" from a caption
            # saying "all metrics are edit distances"). Ground metric and dataset in THIS
            # table's caption, headers, row labels and the sentences that cite it.
            # Grounding against the whole paper let a caption-less Table 4 of edit
            # distances be typed "compression ratio", and a caption-less F3 table be
            # typed "TGS" — both names used elsewhere in the paper. The section heading
            # is not used: a TGS table sat under "Performance on SEAM dataset".
            # Ungrounded metric → the column's header; ungrounded dataset → none.
            labels = [r[view.label_col] for r in view.rows if view.label_col < len(r)]
            local_text = " ".join([view.caption, *(" ".join(p) for p in view.header_paths),
                                   *labels, *view.row_groups, *table_mentions(view, prose_text)])
            ex = {**ex, "columns": [dict(c) for c in ex.get("columns", [])]}
            for col in ex["columns"]:
                j = col.get("index", -1)
                header = view.header_paths[j] if 0 <= j < len(view.header_paths) else []
                # A packed column ("Recall@1 / Recall@3 / nDCG@3") is grounded when each metric is.
                parts = packed_metrics(col.get("metric") or "") or [col.get("metric") or ""]
                if col.get("metric") and not all(metric_grounded(resolver, m, local_text) for m in parts):
                    col["metric"] = header[-1] if header else ""
                if col.get("dataset") and not (resolver.grounded(col["dataset"], local_text)
                                               or abbreviated_in(col["dataset"], local_text)):
                    col["dataset"] = ""
            if ex.get("table_dataset") and not resolver.grounded(ex["table_dataset"], local_text):
                ex["table_dataset"] = ""
            tchunks = [chunk_by_id[c] for c in w.chunk_ids]
            for r in table_relations(ex, view, tchunks):
                raw_rels.append({**r, "_window_text": w.text + "\n" + subject})

    # Rows under a model's group are modes of that model, decided before the generic-name filter
    # sees their labels ("Tiny" is noise on its own, a mode of DeepSeek-OCR under its group).
    modes = attribute_modes(raw_rels, resolver)
    for e, w in deferred:
        if EntityResolver._flatten(clean_surface(e["name"])) not in modes:
            resolver.add(e["name"], e["type"], 1.0, w.chunk_ids, "llm-table", w.text)

    # Relation endpoints become entities (grounded, with the type the relation implies).
    for r in raw_rels:
        for end in ("src", "tgt"):
            name = r["source"] if end == "src" else r["target"]
            implied = _IMPLIED_TYPE.get((r["relation"], end))
            # Table rows are strong evidence that the row label is a MODEL.
            weight = 2.0 if r.get("source_kind") == "table" and end == "src" else 0.5
            if implied:
                resolver.add(name, implied, weight, [r["chunk"]], "relation", r["_window_text"])
        if r["relation"] == "SCORED_ON" and r.get("dataset"):
            resolver.add(r["dataset"], "DATASET", 0.5, [r["chunk"]], "relation", r["_window_text"])

    for cid, hits in gliner_hits.items():
        ctext = chunk_by_id[cid].text
        for surface, etype in hits:
            resolver.add(surface, etype, 0.5, [cid], "gliner", ctext)

    resolver.resolve()
    entities = resolver.finalize()

    def canon(name: str) -> Optional[dict]:
        k = resolver.lookup(clean_surface(name))
        return entities.get(resolver.find(k)) if k else None

    rejected = Counter(resolver.rejected)
    rejected.update(source_rejected)
    rejected_samples = resolver.rejected_samples
    merged: dict[tuple, dict] = {}
    for r in raw_rels:
        rel = r["relation"]
        src, tgt = canon(r["source"]), canon(r["target"])
        if not src or not tgt or src is tgt:
            rejected["rel_unresolved"] += 1
            if len(rejected_samples["rel_unresolved"]) < 20:
                rejected_samples["rel_unresolved"].append(f"{r['source']} {rel} {r['target']}")
            continue
        dom, rng = RELATION_SIGNATURES[rel]
        if not (src["type"] in dom and tgt["type"] in rng):
            if tgt["type"] in dom and src["type"] in rng and rel != "SCORED_ON":
                src, tgt = tgt, src
            else:
                rejected["rel_signature"] += 1
                continue
        dataset, setting, value = "", (r.get("setting") or "").strip(), (r.get("value") or "").strip()
        if rel == "SCORED_ON":
            if r.get("source_kind") != "table" and not _score_source(r, r["_window_text"], resolver):
                rejected["scored_on_ungrounded_value"] += 1
                continue
            d = canon(r.get("dataset") or "") if r.get("dataset") else None
            dataset = d["name"] if d else clean_surface(r.get("dataset") or "")
            key = (src["name"], rel, tgt["name"], dataset.lower(), setting.lower())
        else:
            key = (src["name"], rel, tgt["name"])
        m = merged.setdefault(key, {
            "src": src["name"], "type": rel, "tgt": tgt["name"], "dataset": dataset,
            "setting": setting, "values": Counter(), "chunks": set(), "kinds": set(),
            "higher_is_better": r.get("higher_is_better", "unknown"), "group": r.get("group", ""),
            "table": r.get("table", ""), "row_setting": r.get("row_setting", ""),
            "value_tables": {}, "captions": {}, "unit": r.get("unit", ""),
        })
        if value:
            m["values"][value] += 1
            # which table printed each value ('' for a sentence): two tables with the same headers
            # (pacbayes Tables 4 and 5, bounds and test values) then stay told apart in one edge
            m["value_tables"].setdefault(value, r.get("table", "") if r.get("source_kind") == "table" else "")
        if r.get("source_kind") == "table" and r.get("table"):
            m["captions"].setdefault(r["table"], r.get("caption", ""))
            m["unit"] = m["unit"] or r.get("unit", "")
        m["chunks"].add(r["chunk"])
        m["kinds"].add(r.get("source_kind", "text"))
        if r.get("higher_is_better", "unknown") != "unknown":
            m["higher_is_better"] = r["higher_is_better"]

    # Every SCORED_ON with a dataset implies EVALUATED_ON model → dataset.
    for m in list(merged.values()):
        if m["type"] == "SCORED_ON" and m["dataset"]:
            d = canon(m["dataset"])
            if d and d["type"] == "DATASET":
                k = (m["src"], "EVALUATED_ON", d["name"])
                e = merged.setdefault(k, {"src": m["src"], "type": "EVALUATED_ON", "tgt": d["name"],
                                          "dataset": "", "setting": "", "values": Counter(),
                                          "chunks": set(), "kinds": {"derived"},
                                          "higher_is_better": "unknown", "group": "", "table": "",
                                          "row_setting": "", "value_tables": {}, "captions": {}, "unit": ""})
                e["chunks"] |= m["chunks"]

    relations = []
    for m in merged.values():
        relations.append({
            "src": m["src"], "type": m["type"], "tgt": m["tgt"], "dataset": m["dataset"],
            "setting": m["setting"],
            "value": m["values"].most_common(1)[0][0] if m["values"] else "",
            "values": [v for v, _ in m["values"].most_common()],
            "source_chunks": sorted(m["chunks"]), "evidence": len(m["chunks"]),
            "source_kind": sorted(m["kinds"]), "higher_is_better": m["higher_is_better"],
            "group": m["group"], "table": m["table"], "row_setting": m["row_setting"],
            "value_tables": [m["value_tables"].get(v, "") for v, _ in m["values"].most_common()],
            "captions": [c for c in m["captions"].values() if c], "unit": m["unit"],
            "pages": sorted({p for c in m["chunks"] if c in chunk_by_id for p in chunk_by_id[c].pages}),
        })
    rejected["_samples"] = dict(rejected_samples)
    return entities, relations, rejected


def link_mentions(entities: dict[str, dict], chunks: list[Chunk]) -> list[dict]:
    """Deterministic MENTIONS: every chunk where any alias of the entity occurs."""
    out = []
    for e in entities.values():
        forms = sorted({e["name"], *e["aliases"]}, key=len, reverse=True)
        forms = [f for f in forms if len(f) >= 2]
        if not forms:
            continue
        rx = re.compile(r"(?<![\w-])(?:" + "|".join(re.escape(f) for f in forms) + r")(?![\w-])",
                        re.IGNORECASE if all(len(f) > 3 for f in forms) else 0)
        hit = set(e["chunks"])
        counts = {}
        for c in chunks:
            n = len(rx.findall(c.text))
            if n:
                counts[c.id] = n
                hit.add(c.id)
        e["mention_count"] = sum(counts.values()) or len(hit)
        for cid in hit:
            out.append({"chunk": cid, "name": e["name"], "count": counts.get(cid, 1)})
    return out


# ─────────────────────────────────────────────
# STEP 6 — NEO4J
# ─────────────────────────────────────────────
def ensure_schema(session) -> None:
    for stmt in (
        "CREATE CONSTRAINT entity_name IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE",
        "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
        "CREATE CONSTRAINT section_id IF NOT EXISTS FOR (s:Section) REQUIRE s.id IS UNIQUE",
    ):
        session.run(stmt)
    rows = session.run("SHOW INDEXES YIELD name, type, options WHERE name = 'chunk_embeddings' "
                       "RETURN options").data()
    if rows:
        dims = (rows[0]["options"] or {}).get("indexConfig", {}).get("vector.dimensions")
        if dims != EMBED_DIM:
            _log.warning(f"Vector index has {dims} dims, need {EMBED_DIM} — recreating")
            session.run("DROP INDEX chunk_embeddings IF EXISTS")
            rows = []
    if not rows:
        session.run(f"""
            CREATE VECTOR INDEX chunk_embeddings IF NOT EXISTS FOR (c:Chunk) ON (c.embedding)
            OPTIONS {{indexConfig: {{`vector.dimensions`: {EMBED_DIM},
                                     `vector.similarity_function`: 'cosine'}}}}""")


def _batches(items: list, n: int = 500):
    for i in range(0, len(items), n):
        yield items[i: i + n]


def ingest(driver, title: str, stem: str, sections: list[SectionInfo], chunks: list[Chunk],
           entities: dict[str, dict], relations: list[dict], mentions: list[dict],
           embeddings: Optional[list[list[float]]], clear: bool, *, transaction=None) -> None:
    with (driver.session() if transaction is None else nullcontext(transaction)) as s:
        if clear:
            s.run("MATCH (n) DETACH DELETE n")
            _log.info("🗑️  Neo4j cleared")
        if transaction is None:
            ensure_schema(s)
        s.run("MERGE (p:Paper {stem: $stem}) SET p.title = $title, p.pipeline = 'v2', "
              "p.built_at = datetime()", stem=stem, title=title)

        used_secs = {c.section_id for c in chunks}
        sec_rows = [{**asdict(sec), "path_str": " > ".join(sec.path)} for sec in sections]
        s.run("""UNWIND $rows AS r
                 MERGE (x:Section {id: r.id})
                 SET x.name = r.title, x.number = r.number, x.level = r.level, x.role = r.role,
                     x.path = r.path_str, x.order = r.order, x.has_chunks = r.id IN $used""",
              rows=sec_rows, used=list(used_secs))
        s.run("""UNWIND $rows AS r WITH r WHERE r.parent_id IS NOT NULL
                 MATCH (p:Section {id: r.parent_id}) MATCH (c:Section {id: r.id})
                 MERGE (p)-[:HAS_SUBSECTION]->(c)""", rows=sec_rows)
        s.run("""MATCH (p:Paper {stem: $stem}) MATCH (x:Section) WHERE x.level <= 1 OR x.id = 'sec_000'
                 MERGE (p)-[:HAS_SECTION]->(x)""", stem=stem)

        chunk_rows = [{
            "id": c.id, "order": c.order, "text": c.text, "section": c.section,
            "section_path": " > ".join(c.section_path), "section_id": c.section_id, "role": c.role,
            "type": c.type, "page": c.page, "pages": c.pages, "ref": c.refs[0] if c.refs else "",
            "refs": c.refs, "figure_type": c.figure_type, "table_ref": c.table_ref,
        } for c in chunks]
        for b in _batches(chunk_rows):
            s.run("""UNWIND $rows AS r
                     MERGE (c:Chunk {id: r.id})
                     SET c.order = r.order, c.text = r.text, c.section = r.section,
                         c.section_path = r.section_path, c.section_role = r.role, c.type = r.type,
                         c.page = r.page, c.pages = r.pages, c.ref = r.ref, c.refs = r.refs,
                         c.figure_type = r.figure_type, c.table_ref = r.table_ref
                     WITH c, r MATCH (x:Section {id: r.section_id}) MERGE (x)-[:CONTAINS]->(c)""", rows=b)
        s.run("""MATCH (c:Chunk) WITH c ORDER BY c.order
                 WITH collect(c) AS cs UNWIND range(0, size(cs) - 2) AS i
                 WITH cs[i] AS a, cs[i + 1] AS b MERGE (a)-[:NEXT]->(b)""")

        ent_rows = [{"name": e["name"], "type": e["type"], "aliases": e["aliases"],
                     "mentions": e.get("mention_count", 0), "sources": e["sources"]}
                    for e in entities.values()]
        for b in _batches(ent_rows):
            s.run("""UNWIND $rows AS r MERGE (e:Entity {name: r.name})
                     SET e.type = r.type, e.aliases = r.aliases, e.mention_count = r.mentions,
                         e.sources = r.sources""", rows=b)
        for b in _batches(mentions, 2000):
            s.run("""UNWIND $rows AS r MATCH (c:Chunk {id: r.chunk}) MATCH (e:Entity {name: r.name})
                     MERGE (c)-[m:MENTIONS]->(e) SET m.count = r.count""", rows=b)

        by_type: dict[str, list[dict]] = defaultdict(list)
        for r in relations:
            by_type[r["type"]].append(r)
        for rtype, rows in by_type.items():
            if rtype not in RELATION_TYPES:
                continue
            key = "{dataset: r.dataset, setting: r.setting}" if rtype == "SCORED_ON" else ""
            for b in _batches(rows):
                s.run(f"""UNWIND $rows AS r
                          MATCH (a:Entity {{name: r.src}}) MATCH (b:Entity {{name: r.tgt}})
                          MERGE (a)-[x:`{rtype}` {key}]->(b)
                          SET x.value = r.value, x.values = r.values, x.source_chunks = r.source_chunks,
                              x.evidence = r.evidence, x.source_kind = r.source_kind,
                              x.higher_is_better = r.higher_is_better, x.group = r.group,
                              x.table = r.table, x.pages = r.pages, x.context = r.setting,
                              x.dataset = r.dataset, x.setting = r.setting,
                              x.row_setting = r.row_setting, x.value_tables = r.value_tables,
                              x.captions = r.captions, x.unit = r.unit""", rows=b)

        if embeddings is not None:
            rows = [{"id": c.id, "emb": e} for c, e in zip(chunks, embeddings)]
            for b in _batches(rows, 200):
                s.run("UNWIND $rows AS r MATCH (c:Chunk {id: r.id}) SET c.embedding = r.emb", rows=b)


def embed_chunks(chunks: list[Chunk], title: str,
                 cache: Optional[model_cache.ModelCache] = None) -> list[list[float]]:
    """bge-m3 vectors of the chunks, one chunk per forward pass: on CPU a padded batch of 16 was 1.7x slower,
    and alone a chunk's vector never depends on its neighbours, so `model_cache` can reuse it on a rerun."""
    from sentence_transformers import SentenceTransformer
    local = Path(f"models/{EMBEDDING_MODEL.replace('/', '_')}")
    model = SentenceTransformer(str(local) if local.exists() else EMBEDDING_MODEL)
    texts = [f"{title} | {' > '.join(c.section_path)}\n{c.text}" for c in chunks]
    cache = cache or model_cache.ModelCache()
    t0 = time.time()
    vecs = cache.embed(model_cache.model_identity(EMBEDDING_MODEL, model), texts,
                       lambda todo: model.encode(todo, batch_size=1, show_progress_bar=False, normalize_embeddings=True))
    if len(vecs) and len(vecs[0]) != EMBED_DIM:
        raise RuntimeError(f"{EMBEDDING_MODEL} produced {len(vecs[0])}-d vectors, expected {EMBED_DIM}")
    _log.info(f"📐 Embedded {len(chunks)} chunks in {time.time() - t0:.0f}s ({cache.report()})")
    return [v.tolist() for v in vecs]


class Background:
    """One daemon worker thread for the CPU models (GLiNER, bge-m3), so they run while the main thread waits on
    the extraction LLM: torch releases the GIL. Jobs run in submission order. Daemon, so a failed build exits
    without waiting for a job nobody will read."""

    def __init__(self, name: str = "kg-local-models"):
        self._jobs: queue.Queue = queue.Queue()
        threading.Thread(target=self._run, name=name, daemon=True).start()

    def submit(self, fn) -> Future:
        job: Future = Future()
        self._jobs.put((job, fn))
        return job

    def _run(self) -> None:
        while True:
            job, fn = self._jobs.get()
            if not job.set_running_or_notify_cancel():
                continue
            try:
                job.set_result(fn())
            except BaseException as e:      # handed to whoever calls job.result()
                job.set_exception(e)


def _wait(job: Future, what: str) -> Any:
    t0 = time.time()
    out = job.result()
    if time.time() - t0 >= 1:
        _log.info(f"   ⏳ waited {time.time() - t0:.0f}s for {what} after the extraction calls")
    return out


def print_stats(entities: dict, relations: list[dict], rejected: Counter, chunks: list[Chunk]) -> None:
    print("\n📊 kg_v2 graph statistics")
    print(f"   Chunks        : {len(chunks)}")
    print(f"   Entities      : {len(entities)}  "
          + ", ".join(f"{t}={n}" for t, n in Counter(e['type'] for e in entities.values()).most_common()))
    rt = Counter(r["type"] for r in relations)
    print(f"   Relations     : {len(relations)}  " + ", ".join(f"{t}={n}" for t, n in rt.most_common()))
    so = [r for r in relations if r["type"] == "SCORED_ON"]
    if so:
        print(f"   SCORED_ON     : {len(so)} ({sum(1 for r in so if r['dataset']) / len(so):.0%} with dataset, "
              f"{sum(1 for r in so if 'table' in r['source_kind'])} from tables)")
    print(f"   Rejected      : { {k: v for k, v in rejected.items() if k != '_samples'} }")
    print(f"   GLiNER        : {GLINER_STATUS}")
    deg = Counter()
    for r in relations:
        deg[r["src"]] += 1
        deg[r["tgt"]] += 1
    print("   Top hubs      : " + ", ".join(f"{n} ({d})" for n, d in deg.most_common(8)))


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def build_knowledge_graph(args) -> None:
    out_dir = Path(args.out_dir)
    doc_path = resolve_doc_json(args.pdf, args.doc_json, out_dir)
    stem = doc_path.stem
    doc = load_document(doc_path)
    title = detect_title(doc, fallback=stem)
    _log.info(f"📰 {title}")

    chunks, sections, views = build_chunks(doc)
    if not chunks:
        raise SystemExit("❌ No chunks produced — is the document empty?")
    windows = build_windows(chunks)
    progress.step(f"Split the paper into {len(chunks)} chunks and {len(windows)} extraction windows")
    _log.info(f"🪟 {len(windows)} extraction windows "
              f"({sum(w.kind == 'text' for w in windows)} text, {sum(w.kind == 'table' for w in windows)} table)")

    paper_text = "\n".join(c.text for c in chunks if c.type == "text")
    cache_path = out_dir / f"{stem}.extractions.json"
    cache: dict[str, dict] = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    llm = LLM("extract")
    known: Counter = Counter()
    extractions: dict[str, dict] = {}
    failed = 0
    failed_windows: list[dict] = []     # kept for extraction_report.json (FYP-55)
    cached_windows = 0
    by_id = {c.id: c for c in chunks}

    def window_info(w: Window, **extra) -> dict:
        return {"id": w.id, "kind": w.kind, "section": w.section, "chunk_ids": list(w.chunk_ids),
                "pages": sorted({p for cid in w.chunk_ids for p in by_id[cid].pages}), **extra}

    # GLiNER and the chunk vectors need only the chunks: they run on the CPU while the windows wait on the LLM.
    global GLINER_STATUS
    background = Background()
    gliner_job = None if args.no_gliner else background.submit(
        lambda: {c.id: gliner_extract(c.text) for c in chunks if c.type == "text"})
    embed_job = None
    if not args.dry_run and not args.skip_embeddings:
        _log.info(f"📐 Embedding {len(chunks)} chunks with {EMBEDDING_MODEL} in the background …")
        embed_job = background.submit(lambda: embed_chunks(chunks, title))

    limit = args.max_windows if args.max_windows is not None else len(windows)
    for i, w in enumerate(windows[:limit]):
        progress.step("Extracting entities and relations", i + 1, min(limit, len(windows)))
        if w.id in cache:
            ex = cache[w.id]
            cached_windows += 1
        else:
            try:
                if w.kind == "text":
                    ex = extract_text_window(w, llm, title, known)
                else:
                    ex = extract_table_window(w, views[w.table_ref], llm, title, known, paper_text)
            except LLMUnavailable as e:
                _log.error(f"   window {i + 1}: {e}")
                failed += 1
                failed_windows.append(window_info(w, error=sanitize(e)))
                continue
            cache[w.id] = ex
            cache_path.write_text(json.dumps(cache))      # resume point
        extractions[w.id] = ex
        for e in ex.get("entities", []):
            known[clean_surface(e["name"])] += 1
        _log.info(f"[{i + 1}/{len(windows)}] {w.kind:5s} {w.section[:60]!r} → "
                  f"{len(ex.get('entities', []))} ent, {len(ex.get('relations', ex.get('columns', [])))} "
                  f"{'rel' if w.kind == 'text' else 'cols'} ({ex.get('model', 'cache')})")
    if failed:
        _log.warning(f"⚠️  {failed} windows failed — rerun to retry only those (results are cached)")
        progress.warning(f"{failed} extraction windows failed; the graph will miss their entities")

    gliner_hits: dict[str, list] = {}
    if gliner_job is None:
        GLINER_STATUS = "off (--no-gliner)"
    else:
        progress.step("Recognising entities with GLiNER")
        gliner_hits = _wait(gliner_job, "GLiNER")

    # Which windows the graph is missing, and why, outlives the log (docs/design/run_report.md).
    parse_cache.write_atomic(out_dir / f"{stem}.extraction_report.json", json.dumps({
        "schema_version": 1, "windows_total": len(windows), "attempted": min(limit, len(windows)),
        "from_cache": cached_windows, "failed": failed_windows, "max_windows": args.max_windows,
        "not_attempted": [window_info(w) for w in windows[limit:]], "gliner": GLINER_STATUS,
    }, indent=1, ensure_ascii=False).encode("utf-8"))

    full_text = "\n".join(c.text for c in chunks)
    progress.step("Resolving entities and checking relations")
    entities, relations, rejected = assemble(chunks, windows, extractions, views, gliner_hits, full_text)
    mentions = link_mentions(entities, chunks)

    graph_path = out_dir / f"{stem}.graph.json"
    graph_path.write_text(json.dumps({
        "title": title, "stem": stem, "sections": [asdict(s) for s in sections],
        "chunks": [asdict(c) for c in chunks], "entities": entities, "relations": relations,
        "mentions": mentions, "rejected": dict(rejected), "llm_usage": llm.usage,
    }, indent=1, ensure_ascii=False, default=list), encoding="utf-8")
    _log.info(f"💾 Graph payload → {graph_path}")
    print_stats(entities, relations, rejected, chunks)
    print(llm.usage_report())

    if args.dry_run:
        print("\n(dry run — Neo4j not touched)")
        return

    embeddings = None
    if embed_job is not None:
        progress.step(f"Embedding {len(chunks)} chunks (bge-m3)")
        embeddings = _wait(embed_job, "the chunk embeddings")
        # Save the vectors already computed for this exact graph, never re-embed for demos.
        from saved_retrieval import save_retrieval
        save_retrieval(out_dir / f"{stem}.retrieval.json", graph_path, embeddings)

    from neo4j import GraphDatabase
    progress.step("Writing the graph to Neo4j")
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    try:
        ingest(driver, title, stem, sections, chunks, entities, relations, mentions,
               embeddings, clear=not args.no_clear)
    finally:
        driver.close()
    _log.info("✅ kg_v2 complete — graph written to Neo4j")


def main() -> None:
    ap = argparse.ArgumentParser(description="kg_v2 — knowledge graph construction")
    ap.add_argument("pdf", nargs="?", default=None, help="same path given to richy_v2.py")
    ap.add_argument("--doc-json", default=None)
    ap.add_argument("--out-dir", default=str(OUT_DIR_DEFAULT))
    ap.add_argument("--dry-run", action="store_true", help="extract + resolve, write graph.json, skip Neo4j")
    ap.add_argument("--no-gliner", action="store_true")
    ap.add_argument("--skip-embeddings", action="store_true")
    ap.add_argument("--no-clear", action="store_true", help="don't wipe Neo4j first")
    ap.add_argument("--max-windows", type=int, default=None, help="cap LLM windows (testing)")
    ap.add_argument("--setup-gliner", action="store_true",
                    help="one-time (needs network, HF_HUB_OFFLINE=0): store GLiNER's backbone locally")
    args = ap.parse_args()
    if args.setup_gliner:
        return setup_gliner()
    build_knowledge_graph(args)


if __name__ == "__main__":
    sys.exit(main())
