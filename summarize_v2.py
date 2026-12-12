"""
summarize_v2.py — Stage 3 v2: GraphRAG field-by-field summarisation.

v1 (summarize.py) is untouched; this file is a side-by-side alternative with the
same SUMMARY_SCHEMA fields and the same output layout, so eval_summary.py /
ragas_eval_summaries.py can score both. See decisions.md §4. What changed:

  Retrieval  hybrid candidates — dense (bge-m3, several queries per field) + BM25
             (exact model names / numbers, where embeddings are weak) + section-ROLE
             retrieval — fused with Reciprocal Rank Fusion, THEN cross-encoder
             reranked, then de-duplicated and packed to a token budget.
             (v1 truncated the candidate list to 8 *before* reranking, so the
             section-based chunks it had just added were almost always cut.)
             Fields with a home section (conclusion, introduction, limitations,
             abstract) always keep its best chunks; appendix chunks only count
             for fields that ask for them. The reranker sees "section: text" with
             display LaTeX collapsed, and runs in a background thread while the
             LLM answers the previous field.
  Index      exact cosine over the paper's chunks in memory; works whatever the
             stored embedding dimension is (v1 queried a 1024-d model against the
             384-d vectors kg.py wrote).
  Graph      primary model chosen by title/abstract match + degree (v1: raw degree,
             often a heavily-cited baseline); results rendered as per-benchmark
             comparison tables from SCORED_ON(value, dataset, setting) edges.
  Figures    figure chunks reranked against the field question (v1 took the first
             two of the right type).
  Grounding  answers cite evidence ids; every number in an answer must appear in the
             evidence, otherwise one automatic repair pass; citations stripped in the
             final markdown unless --keep-citations.
  Output     paper_summary_v2.md by default (v1 wrote gpt_oss_kg3_summary_v2.md,
             which server.js never reads); --output paper_summary.md for the server.

Usage
    python summarize_v2.py
    python summarize_v2.py --field results --keep-citations
    python summarize_v2.py --output paper_summary.md
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
from dotenv import load_dotenv
from pydantic import BaseModel

from comparison_facts import (
    COMPARISON_FIELDS,
    Group,
    antecedents,
    base_name,
    comparison_groups,
    comparison_prompt,
    mode_name,
    name_spans,
    named_rows,
    pick_groups,
    row_label,
    same,
)
from doc_utils import (
    DIGIT_GROUP_GAP,
    THIN_GAP,
    UNVERIFIED_MARK,
    classify_section,
    join_digit_groups,
    numeric_tokens,
    rerank_passage,
)
from evidence_conflicts import FIGURE_CHARS, build_table_index, reconcile_figures, reconcile_texts, table_contexts
from fact_plan import (
    FIELD_REQUIREMENTS, PAPER_FACT, PLAN_MAX_REQUIRED, STATEMENT_MAX_REQUIRED, PlannedFact, build_plan, carries_value, check_fact, claims_version, coverage_report, model_names, names_term, number_values, plan_prompt, plan_stages,
    quantities, required_written, same_quantity,
)
from llm_client import LLM, AttemptReserved, LLMResult, LLMUnavailable, attempt_report
import paper_kind
from results_core import align_rows, comparison_direction, comparison_key, identity_label, rank_rows
from settings import neo4j_settings
from summary_policy import EvidencePolicy, evidence_policy
from summary_expansion import expand_passages
import fact_inventory
import model_cache
import progress

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
_log = logging.getLogger("summarize_v2")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD = neo4j_settings()   # settings.py: same env vars and defaults
EMBEDDING_MODEL = "BAAI/bge-m3"
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
OUTPUT_PATH = Path("paper_summary_v2.md")
DEBUG_PATH = Path("summary_debug_v2.json")

CANDIDATES_PER_LIST = 15
RERANK_POOL = 20               # cross-encoder pairs per field: ~1 s each on this CPU
RERANK_MAX_LENGTH = 512
MAX_ANCHORS = 2
CHUNK_BUDGET_CHARS = 7000      # ≈1.8K tokens of chunk evidence per field (gpt-oss: 8K TPM)
NUMERIC_CHUNK_BUDGET = 8500
MAX_CHUNKS = 7
# A passage of at most SHORT_PASSAGE_CHARS (a heading's lead-in, a chunk cut at a section edge) counts as half a
# slot of the expanded policy's passage cap: in Attention's architecture field three such fragments (135-230
# chars) held three of the 14 slots, packing stopped at 7,934 of 14,000 characters, and the 1,166-char
# "3.2.3 Applications of Attention" passage was the one cut (2026-11-15). Legacy packing is unchanged.
SHORT_PASSAGE_CHARS = 300
# FYP-132: chunks, figures and graph facts share one evidence budget per field, measured on the rendered
# evidence (build_evidence): the chunk budget (chunk texts only, as retrieve packs them), FIGURE_CHARS per
# figure, EVIDENCE_HEADER_CHARS per chunk / figure block for its "[E#] table (section, page)" header and
# GRAPH_FACT_CHARS. Graph facts take what the rendered chunks and figures leave of it.
GRAPH_FACT_CHARS = 1500
EVIDENCE_HEADER_CHARS = 100
FIELD_MAX_TOKENS = 1200
SYNTH_MAX_TOKENS = 600
NON_CONTENT_ROLES = {"references", "acknowledgments", "contents"}

# Same fields and questions as v1 (kept identical for evaluation comparability).
SUMMARY_SCHEMA = {
    "abstract": ("Provide a concise overview of the entire paper, including the problem, "
                 "method, and main findings. This should serve as a standalone abstract."),
    "problem": ("What problem or research gap does this paper address? "
                "What limitations of existing approaches motivate this work?"),
    "approach": ("What is the core idea or key insight of the proposed method? "
                 "How does the proposed approach differ from prior work? "
                 "RULE: Do NOT include standard visualisation or interpretability tools used "
                 "only for analysis as part of the core methodology, "
                 "unless they are the primary novel contribution of the paper."),
    "architecture": ("What are the key components or design choices of the proposed method? "
                     "How do they interact and what role does each play?"),
    "training": ("What training procedure, datasets, or experimental setup were used? "
                 "How was the method implemented or optimised?"),
    "evaluation": ("What experiments or evaluations are reported? "
                   "What metrics, benchmarks, or datasets were used?"),
    "results": ("What are the specific quantitative and qualitative results achieved? "
                "Include key numbers, scores, and performance comparisons."),
    "comparisons": ("How does the proposed method compare to prior work and baselines? "
                    "Which approaches were compared and what were the outcomes?"),
    "contributions": ("What are the main claimed contributions of this paper? "
                      "What does this work advance beyond the current state of the art?"),
    "implications": ("What are the stated limitations, future directions, or open problems? "
                     "What does this work not yet address or solve?"),
    "conclusion": ("What is the final takeaway of the paper? "
                   "Provide a high-level summary of the overall research impact."),
}

# Extra retrieval queries per field (multi-query retrieval, no LLM cost).
FIELD_QUERIES = {
    "abstract": ["we propose a novel method that achieves", "in this paper we present"],
    "problem": ["existing methods suffer from limitations", "challenge motivation research gap"],
    "approach": ["our key idea is", "the proposed method works by", "unlike previous approaches"],
    "architecture": ["consists of an encoder decoder module component", "architecture overview figure"],
    "training": ["training data dataset collection", "trained for epochs learning rate batch size optimizer",
                 "training stages pipeline"],
    "evaluation": ["we evaluate on benchmark metric", "evaluation setup datasets metrics"],
    "results": ["achieves accuracy precision score table results", "outperforms state-of-the-art"],
    "comparisons": ["compared with baselines outperforms", "comparison table previous methods"],
    "contributions": ["our contributions are", "the main contributions of this work"],
    "implications": ["limitations future work", "remains an open problem we plan to"],
    "conclusion": ["in conclusion we", "this work demonstrates"],
}

# Which section roles (from kg_v2) are relevant to each field.
FIELD_ROLES = {
    "abstract": ["abstract", "introduction", "conclusion"],
    "problem": ["abstract", "introduction", "related_work"],
    "approach": ["method", "abstract", "introduction"],
    "architecture": ["method"],
    "training": ["training", "data", "experiments", "appendix"],
    "evaluation": ["experiments", "results"],
    "results": ["results", "experiments", "abstract"],
    "comparisons": ["results", "experiments"],
    "contributions": ["introduction", "abstract", "conclusion"],
    "implications": ["limitations", "discussion", "conclusion"],
    "conclusion": ["conclusion", "discussion", "abstract"],
}
NUMERIC_FIELDS = {"evaluation", "results", "comparisons"}

# Fields whose answer lives in one known section. Its best chunks are always kept
# (up to MAX_ANCHORS): on a theory paper the 487-char "7 Conclusion" chunk lost to
# appendix proofs for the conclusion field, and the summary said the paper had none.
ANCHOR_ROLES = {
    "abstract": ["abstract"],
    "problem": ["introduction"],
    "contributions": ["introduction"],
    "implications": ["limitations", "conclusion"],
    "conclusion": ["conclusion"],
}

# Coverage categories (generic, no paper terms): a field's answer needs several kinds of passage
# and the fused pool, ranked by overlap with the field question, can miss a whole kind. Each
# query is retrieved on its own (dense + BM25, RRF) and its best
# COVERAGE_PER_QUERY chunks are admitted to the rerank pool, evicting at most COVERAGE_MAX_EXTRA
# of the lowest-fused entries so the pool stays RERANK_POOL pairs. See docs/design/coverage_retrieval.md.
COVERAGE_QUERIES = {
    "training": {
        "procedure": ["training stages pipeline first stage second stage",
                      "training procedure pretraining fine-tuning stages"],
        "data": ["data samples examples per language or domain, collected from sources",
                 "data mixture proportions percent of the training data",
                 "sequence length in tokens of the training data"],
        "implementation": ["batch size learning rate optimizer GPUs hardware schedule",
                           "implementation details epochs steps"],
    },
}
COVERAGE_PER_QUERY = 1         # chunks per coverage query admitted to the pool
COVERAGE_TOP = 5               # chunks per query / category tagged in the trace (`coverage`)
COVERAGE_MAX_EXTRA = 4         # pool entries a field's coverage admissions may displace
# Slots of the MAX_CHUNKS packing held for a category's best chunk(s) before the rest is filled by
# rerank score (FYP-34). A category with no candidate leaves its slots to the general fill.
COVERAGE_SLOTS = {"training": {"procedure": 1, "data": 2, "implementation": 1}}
# A chunk covers a coverage query in packing when it is among the query's best COVERAGE_PACK_TOP chunks
# (FYP-127). A chunk already chosen covers the queries of every category, and a slot goes only to a chunk
# that covers a query no chosen chunk covers.
COVERAGE_PACK_TOP = 2
# Complementary packing (FYP-100, docs/design/coverage_retrieval.md). The FYP-8 diagnosis found these
# fields' evidence crowded out by near-alike chunks: four row windows of one table, or architecture and
# introduction passages in `training`. No extra reranker pair, no LLM call; other fields pack as before.
# - TABLE_SLOTS (evaluation, results): the best-ranked chunks of up to that many distinct tables
#   (TABLE_SLOT_CHUNKS each; a related-work table describes prior work) are kept before the general fill.
# - TABLE_CHUNK_CAP (all four): one table contributes at most that many chunks.
# - TOPIC_FIRST_FIELDS: after the slots, chunks whose section role is in FIELD_ROLES fill first.
TABLE_SLOT_FIELDS = {"evaluation", "results"}
TABLE_SLOTS = 3
TABLE_SLOT_CHUNKS = 2
TABLE_SLOT_SKIP_ROLES = {"related_work"}
TABLE_CAP_FIELDS = {"training", "architecture", "evaluation", "results"}
TABLE_CHUNK_CAP = 2
TOPIC_FIRST_FIELDS = {"training", "architecture"}
# Table admission (FYP-128): in TABLE_SLOT_FIELDS, when one table's row windows crowd the rerank pool
# (DeepSeek Table 3: 9 of 20), a table of the field's own sections with no chunk in it is admitted in place
# of the lowest-ranked non-table entry, so the table slots can choose it. At most TABLE_ADMIT_MAX per field.
TABLE_ADMIT_MAX = 3
# The passages a field's inventory facts come from may take this share of its passages (7 of 14), so the
# ranking, the coverage slots and the table slots keep the other half. A judgment, not a calibrated value.
FACT_SOURCE_SHARE = 0.5
_TABLE_LABEL = re.compile(r"^\s*Table\s+([A-Za-z]?\d+[a-z]?)\b", re.I)

FIELD_FIGURE_TYPES = {
    "problem": ["METHODOLOGY_FIGURE"],
    "approach": ["METHODOLOGY_FIGURE", "ARCHITECTURE_DIAGRAM"],
    "architecture": ["ARCHITECTURE_DIAGRAM"],
    "training": ["DATASET_SAMPLE", "METHODOLOGY_FIGURE"],
    "evaluation": ["RESULT_CHART"],
    "results": ["RESULT_CHART"],
    "comparisons": ["RESULT_CHART"],
    "contributions": ["RESULT_CHART", "EXAMPLE_OUTPUT"],
    "implications": ["EXAMPLE_OUTPUT", "RESULT_CHART"],
}


# ─────────────────────────────────────────────
# CORPUS
# ─────────────────────────────────────────────
@dataclass
class ChunkRec:
    id: str
    order: int
    text: str
    section: str
    section_path: str
    role: str
    type: str
    pages: list[int]
    figure_type: str
    embedding: Optional[np.ndarray] = None

    @property
    def page_label(self) -> str:
        return f"p.{self.pages[0]}" if self.pages else ""


@dataclass
class Corpus:
    title: str
    chunks: list[ChunkRec]
    emb: Optional[np.ndarray] = None
    bm25: Optional["BM25"] = None
    by_id: dict = field(default_factory=dict)
    mentions: list[dict] = field(default_factory=list)
    relations: list[dict] = field(default_factory=list)


_FIG_TAG = re.compile(r"\[(RESULT_CHART|ARCHITECTURE_DIAGRAM|EXAMPLE_OUTPUT|METHODOLOGY_FIGURE|"
                      r"DATASET_SAMPLE|OTHER)\]")


def load_corpus(driver) -> Corpus:
    with driver.session() as s:
        rows = s.run("""
            MATCH (c:Chunk)
            OPTIONAL MATCH (sec:Section)-[:CONTAINS]->(c)
            RETURN c.id AS id, c.order AS ord, c.text AS text, coalesce(c.section, sec.name) AS section,
                   c.section_path AS path, c.section_role AS role, c.type AS type, c.page AS page,
                   c.pages AS pages, c.figure_type AS ftype, c.embedding AS emb
        """).data()
        title_row = s.run("MATCH (p:Paper) RETURN p.title AS t LIMIT 1").single()
    title = title_row["t"] if title_row else ""

    chunks = []
    for r in rows:
        text = (r["text"] or "").strip()
        if not text:
            continue
        section = r["section"] or ""
        role = r["role"] or classify_section(section) or "other"   # v1 graphs have no roles
        ctype = r["type"] or "text"
        ftype = r["ftype"] or ""
        if not ftype and ctype == "picture":
            m = _FIG_TAG.search(text)
            ftype = m.group(1) if m else ""
        if ctype == "picture":
            text = re.sub(r"\[KV:[^\]]*\]", "", text).strip()
        order = r["ord"] if r["ord"] is not None else int(re.sub(r"\D", "", r["id"] or "0") or 0)
        pages = r["pages"] or ([r["page"]] if r["page"] is not None else [])
        emb = np.asarray(r["emb"], dtype=np.float32) if r["emb"] else None
        chunks.append(ChunkRec(id=r["id"], order=order, text=text, section=section,
                               section_path=r["path"] or section, role=role, type=ctype,
                               pages=pages, figure_type=ftype, embedding=emb))
    chunks.sort(key=lambda c: c.order)
    corpus = Corpus(title=title, chunks=chunks, by_id={c.id: c for c in chunks})
    corpus.bm25 = BM25([c.text for c in chunks])
    _log.info(f"📚 Loaded {len(chunks)} chunks "
              f"({Counter(c.role for c in chunks).most_common(6)})")
    return corpus


def load_passage_graph(driver, corpus: Corpus) -> None:
    """Load bounded provenance/mentions once; only an unambiguous single paper may expand passages."""
    from summary_expansion import RELATIONS
    ids = list(corpus.by_id)
    with driver.session() as session:
        papers = session.run("MATCH (p:Paper) RETURN count(p) AS count").single()
        if not papers or papers.get("count") != 1:
            raise ValueError("graph-assisted summary requires exactly one active paper")
        corpus.mentions = session.run("""
            MATCH (p:Paper)-[:HAS_SECTION|HAS_SUBSECTION*1..8]->(:Section)-[:CONTAINS]->(c:Chunk)
            WHERE c.id IN $ids
            MATCH (c)-[:MENTIONS]->(e:Entity)
            RETURN DISTINCT c.id AS chunk, e.name AS name
        """, ids=ids).data()
        corpus.relations = session.run("""
            MATCH (a:Entity)-[r]->(b:Entity)
            WHERE type(r) IN $types AND any(cid IN coalesce(r.source_chunks, []) WHERE cid IN $ids)
            RETURN a.name AS src, b.name AS tgt, type(r) AS type,
                   [cid IN coalesce(r.source_chunks, []) WHERE cid IN $ids] AS source_chunks
        """, ids=ids, types=sorted(RELATIONS)).data()


def corpus_from_graph(graph: dict) -> Corpus:
    """Read one saved graph without activating/wiping Neo4j or embedding any text."""
    chunks = []
    for n, r in enumerate(graph["chunks"]):
        path = r.get("section_path") or r.get("section", "")
        path = " > ".join(path) if isinstance(path, list) else path
        chunks.append(ChunkRec(r["id"], r.get("order", n), r["text"], r.get("section", ""), path,
                               r.get("role", "other"), r.get("type", "text"), r.get("pages", []),
                               r.get("figure_type", "")))
    if not chunks or len({c.id for c in chunks}) != len(chunks):
        raise ValueError("saved graph needs nonempty unique chunks")
    corpus = Corpus(graph.get("title", ""), sorted(chunks, key=lambda c: c.order),
                    mentions=graph.get("mentions", []), relations=graph.get("relations", []))
    corpus.by_id = {c.id: c for c in chunks}
    corpus.bm25 = BM25([c.text for c in corpus.chunks])
    return corpus


# ─────────────────────────────────────────────
# RETRIEVAL PRIMITIVES
# ─────────────────────────────────────────────
_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(d)) for d in docs]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = (sum(self.lens) / len(self.lens)) if self.lens else 1.0
        df = Counter(t for d in self.docs for t in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.docs), dtype=np.float32)
        for i, (d, L) in enumerate(zip(self.docs, self.lens)):
            s = 0.0
            for t in q:
                f = d.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg))
            out[i] = s
        return out


class Models:
    """Lazy-loaded local models; degrade gracefully when weights are not cached."""

    def __init__(self, use_rerank: bool = True):
        self.encoder = None
        self.reranker = None
        self.cache = model_cache.ModelCache()     # reranker scores; a rerun of the same paper reuses them
        try:
            from sentence_transformers import SentenceTransformer
            local = Path(f"models/{EMBEDDING_MODEL.replace('/', '_')}")
            self.encoder = SentenceTransformer(str(local) if local.exists() else EMBEDDING_MODEL)
        except Exception as e:
            _log.warning(f"⚠️  Embedding model unavailable ({str(e)[:120]}) — dense retrieval disabled, "
                         f"BM25 + section roles only")
        if use_rerank:
            try:
                from sentence_transformers import CrossEncoder
                self.reranker = CrossEncoder(RERANKER_MODEL, max_length=RERANK_MAX_LENGTH)
            except Exception as e:
                _log.warning(f"⚠️  Reranker unavailable ({str(e)[:120]}) — using fused ranking only")
        self.reranker_id = model_cache.model_identity(RERANKER_MODEL, self.reranker)

    def embed(self, texts: list[str]) -> Optional[np.ndarray]:
        if self.encoder is None:
            return None
        return np.asarray(self.encoder.encode(texts, normalize_embeddings=True, batch_size=16),
                          dtype=np.float32)


def cross_scores(models: Models, question: str, passages: Sequence[str]) -> list[float]:
    """Cross-encoder scores of (question, passage), one pair per forward pass: on CPU that was 1.2x faster than
    batches of 4 with the same scores, and a score that depends on nothing else can come from `models.cache`
    (absent on a test's stand-in, which is then called directly)."""
    def predict(todo: list[str]) -> list[float]:
        return [float(x) for x in models.reranker.predict([(question, p) for p in todo], batch_size=1)]
    cache = getattr(models, "cache", None)
    if cache is None:
        return predict(list(passages))
    return cache.scores(models.reranker_id, RERANK_MAX_LENGTH, question, passages, predict)


def prepare_dense(corpus: Corpus, models: Models) -> None:
    """Use stored vectors when they match the query model; otherwise re-embed locally."""
    if models.encoder is None:
        return
    dim = models.encoder.get_sentence_embedding_dimension()
    stored_ok = all(c.embedding is not None and c.embedding.shape[0] == dim for c in corpus.chunks)
    if stored_ok:
        m = np.stack([c.embedding for c in corpus.chunks])
        corpus.emb = m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-9, None)
    else:
        _log.warning(f"Stored chunk embeddings missing or not {dim}-d (graph built by kg.py v1?) "
                     f"— re-embedding {len(corpus.chunks)} chunks locally")
        corpus.emb = models.embed([f"{c.section_path}\n{c.text}" for c in corpus.chunks])


def rrf(rank_lists: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    scores: dict[int, float] = defaultdict(float)
    for lst in rank_lists:
        for rank, idx in enumerate(lst):
            scores[idx] += 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: -x[1])


def _jaccard(a: str, b: str) -> float:
    ta, tb = set(tokenize(a)), set(tokenize(b))
    return len(ta & tb) / max(1, len(ta | tb))


def coverage_rankings(field_name: str, corpus: Corpus, models: Models,
                      eligible_set: set[int]) -> dict[str, list[list[int]]]:
    """Per coverage category of the field: one ranked list of eligible chunk indices per query
    (dense + BM25 for that query, fused with RRF; at most COVERAGE_TOP each). Empty for fields
    without categories. Costs one local embed call per category, no reranker pass, no LLM call."""
    out: dict[str, list[list[int]]] = {}
    for cat, queries in COVERAGE_QUERIES.get(field_name, {}).items():
        qv = models.embed(queries) if corpus.emb is not None else None

        def top(scores: np.ndarray) -> list[int]:
            order = np.argsort(-scores)
            return [int(i) for i in order if int(i) in eligible_set and scores[int(i)] > 0][:CANDIDATES_PER_LIST]

        per_query = []
        for n, q in enumerate(queries):
            lists = [top(corpus.bm25.scores(q))]
            if qv is not None:
                lists.append(top(corpus.emb @ qv[n]))
            per_query.append([i for i, _ in rrf(lists)][:COVERAGE_TOP])
        out[cat] = [r for r in per_query if r]
    return {c: r for c, r in out.items() if r}


def coverage_tags(cats: dict[str, list[list[int]]]) -> dict[str, list[int]]:
    """Per category, its chunks best first over all its queries (RRF), for the trace's `coverage`."""
    return {c: [i for i, _ in rrf(rs)][:COVERAGE_TOP] for c, rs in cats.items()}


def admit_coverage(pool: list[int], cats: dict[str, list[list[int]]]) -> tuple[list[int], dict[int, str]]:
    """Make sure the best COVERAGE_PER_QUERY chunks of every coverage query are in the rerank pool.

    `pool` is the fused top RERANK_POOL (best first). A missing chunk replaces the lowest-ranked pool
    entry that no coverage query wants, at most COVERAGE_MAX_EXTRA times, so len(pool) never exceeds
    RERANK_POOL (a pool with free room just takes the chunk).
    Queries are visited round-robin (every category's first query before any second query).
    Returns the new pool and {chunk index: category} for the chunks admitted this way."""
    turns = [(cat, r[:COVERAGE_PER_QUERY]) for n in range(max(len(rs) for rs in cats.values()))
             for cat, rs in cats.items() if n < len(rs) for r in [rs[n]]]
    protected = {i for _, want in turns for i in want}
    pool = list(pool)
    admitted: dict[int, str] = {}
    for cat, want in turns:
        for i in want:
            if i in pool or len(admitted) >= COVERAGE_MAX_EXTRA:
                continue
            victims = [j for j in reversed(pool) if j not in protected]
            if len(pool) >= RERANK_POOL:           # a full pool gives up its lowest unwanted entry
                if not victims:
                    continue
                pool.remove(victims[0])
            pool.append(i)
            admitted[i] = cat
    return pool, admitted


def table_label(chunk: ChunkRec) -> Optional[str]:
    """"Table 3" for a chunk of Table 3 (table chunks start with their caption label), else None."""
    m = _TABLE_LABEL.match(chunk.text) if chunk.type == "table" else None
    return f"Table {m.group(1)}" if m else None


def admit_tables(pool: list[int], order: list[int], chunks: list[ChunkRec],
                 roles: Sequence[str]) -> tuple[list[int], dict[int, str]]:
    """Give each table of the field's own sections a chunk in a rerank pool crowded by one table (FYP-128).

    `pool` is the rerank pool (best first); `order` ranks the eligible chunks the pool may draw from (best
    first). Only while some table holds more than TABLE_SLOT_CHUNKS pool entries (its row windows; packing
    keeps at most TABLE_CHUNK_CAP of them) does a table (`table_label`) whose section role is in `roles` and
    that has no chunk in the pool get its first chunk in `order` admitted, tables taken in that order, at
    most TABLE_ADMIT_MAX. In a full pool it replaces the lowest-ranked entry that is no table's chunk: the
    crowding table keeps all its windows, because the fused rank cannot tell which hold the main system's
    rows (DeepSeek Table 3's lowest window does). The pool never exceeds RERANK_POOL. Returns the new pool
    and {chunk index: table label} for the chunks admitted this way."""
    pool = list(pool)
    admitted: dict[int, str] = {}
    count = Counter(table_label(chunks[i]) for i in pool)
    present = set(count) - {None}
    if not any(n > TABLE_SLOT_CHUNKS for label, n in count.items() if label):
        return pool, admitted
    for i in order:
        label = table_label(chunks[i])
        if len(admitted) >= TABLE_ADMIT_MAX:
            break
        if not label or label in present or chunks[i].role not in roles:
            continue
        present.add(label)
        if len(pool) >= RERANK_POOL:
            victims = [j for j in reversed(pool) if table_label(chunks[j]) is None]
            if not victims:
                break
            pool.remove(victims[0])
        pool.append(i)
        admitted[i] = label
    return pool, admitted


def _pack(ranked: list[tuple[int, float]], chunks: list[ChunkRec], budget: int,
          slots: Optional[dict[str, int]] = None,
          cat_rank: Optional[dict[str, list[list[int]]]] = None,
          table_slots: int = 0, table_cap: int = 0, topic_first: Optional[set[int]] = None,
          max_chunks: Optional[int] = None, allow_oversized: bool = True, short_chars: int = 0,
          first: Sequence[int] = (),
          ) -> tuple[list[tuple[int, float]], dict[int, str], dict[int, str]]:
    """Pack ranked candidates into at most MAX_CHUNKS chunks within `budget` characters.

    Plain mode (no `slots`): walk `ranked`, skipping near-duplicates (Jaccard > 0.6 against a chosen
    chunk) and chunks over the budget. With `slots` ({category: n}) and `cat_rank` (per category, one
    ranked list per coverage query): first reserve up to n chunks per category, then fill the rest
    in `ranked` order. A query is covered by a chosen chunk among its best COVERAGE_PACK_TOP, whatever
    category chose it (FYP-127); a reservation goes only to a chunk in the list of a query still uncovered,
    preferring one of its best chunks, then the most such queries, then rank, so a category's slots
    spread over its queries and a category already covered gives its slots to the fill.
    Complementary packing (FYP-100), all off by default: `table_slots` keeps the best-ranked
    TABLE_SLOT_CHUNKS chunks of up to that many distinct tables (TABLE_SLOT_SKIP_ROLES excluded) after
    the category slots; `table_cap` limits any one table's chunks; `topic_first` fills those candidates
    before the rest. Returns (chosen, status, reserved_for): `status` per candidate (`chosen` /
    `near_duplicate` / `budget` / `table_cap`; absent when never reached) and `reserved_for`
    {chunk index: category, "table" or "fact"}. `first`: candidates taken before every slot, in that order
    (the passages a field's inventory facts come from), reserved as "fact"."""
    max_chunks = MAX_CHUNKS if max_chunks is None else max_chunks
    chosen: list[tuple[int, float]] = []
    status: dict[int, str] = {}
    reserved: dict[int, str] = {}
    used = 0
    taken = 0.0                            # slots of max_chunks used
    score = dict(ranked)

    def cost(i: int) -> float:
        return 0.5 if short_chars and len(chunks[i].text) <= short_chars else 1.0

    def full() -> bool:
        return taken >= max_chunks

    def verdict(i: int) -> Optional[str]:
        if taken + cost(i) > max_chunks:
            return "max_chunks"           # half a slot is left and this chunk needs a whole one
        if any(_jaccard(chunks[i].text, chunks[j].text) > 0.6 for j, _ in chosen):
            return "near_duplicate"       # overlapping windows
        label = table_label(chunks[i]) if table_cap else None
        if label and sum(table_label(chunks[j]) == label for j, _ in chosen) >= table_cap:
            return "table_cap"
        if used + len(chunks[i].text) > budget and (chosen or not allow_oversized):
            return "budget"
        return None

    def take(i: int, why: Optional[str] = None) -> None:
        nonlocal used, taken
        taken += cost(i)
        chosen.append((i, score[i]))
        status[i] = "chosen"
        if why:
            reserved[i] = why
        used += len(chunks[i].text)

    for i in first:
        if i not in score or full():
            continue
        v = verdict(i)
        if v is None:
            take(i, "fact")
        else:
            status[i] = v
    for cat, n_slots in (slots or {}).items():
        queries = (cat_rank or {}).get(cat, [])
        best = [r[:COVERAGE_PACK_TOP] for r in queries]
        # FYP-127: what earlier categories chose counts here too ("Training Pipelines" passages answer the
        # procedure, data and implementation queries at once), so a covered category gives its slots back.
        # Only a query's best COVERAGE_PACK_TOP chunks cover it.
        covered = {n for n, r in enumerate(best) if any(i in r for i, _ in chosen)}
        for _ in range(n_slots):
            if full():
                break
            # a slot goes only to a chunk in an uncovered query's list: one of its best chunks first, then
            # (when those are duplicates or over budget) the rest of the list; most such queries, then rank
            cands = [(i, {n for n, r in enumerate(queries) if i in r} - covered) for i, _ in ranked
                     if i not in status]
            cands = [(i, qs) for i, qs in cands if qs]
            cands.sort(key=lambda x: (-sum(x[0] in best[n] for n in x[1]), -len(x[1])))   # stable: then rank
            pick = None
            for i, qs in cands:
                v = verdict(i)
                if v is None:
                    pick = (i, qs)
                    break
                status[i] = v
            if pick is None:
                break
            i, qs = pick
            take(i, cat)
            covered |= {n for n in qs if i in best[n]} or qs   # a fallback pick covers what it was taken for
    tables: list[str] = []
    for i, _ in ranked:                    # table slots: distinct tables in the order of their best chunk
        label = table_label(chunks[i])
        if len(tables) >= table_slots or full():
            break
        if not label or label in tables or chunks[i].role in TABLE_SLOT_SKIP_ROLES:
            continue
        tables.append(label)
        kept = sum(table_label(chunks[j]) == label for j, _ in chosen)
        for j, _ in ranked:
            if kept >= TABLE_SLOT_CHUNKS or full():
                break
            if table_label(chunks[j]) == label and status.get(j) != "chosen" and verdict(j) is None:
                take(j, "table")
                kept += 1
    fill = ranked if topic_first is None else (
        [x for x in ranked if x[0] in topic_first] + [x for x in ranked if x[0] not in topic_first])
    for i, _ in fill:
        if status.get(i) == "chosen" or full():
            continue
        v = verdict(i)
        if v is not None:
            status[i] = v
            continue
        take(i)
    return chosen, status, reserved


# Retrieval levels for the ablation (docs/agents/retrieval.md), each adding one component to the one before:
#   dense    bge-m3 cosine lists for the field question and its FIELD_QUERIES, fused by RRF; no reranker
#   hybrid   + BM25 lists and the cross-encoder reranker
#   nograph  + section roles, tables, coverage, anchors and structural expansion (Chunk/NEXT, sections)
#   full     + the knowledge graph: entity / relation hops and graph-fact source chunks in expansion
# Every level packs to the same character budget and passage cap. Graph facts ([G#] lines) are the caller's:
# summarize_v2.main adds them only at `full`.
RETRIEVAL_LEVELS = ("dense", "hybrid", "nograph", "full")


def retrieve(field_name: str, question: str, corpus: Corpus, models: Models,
             trace: Optional[list] = None, *, policy: Optional[EvidencePolicy] = None,
             sources: Sequence[str] = (), expansion_trace: Optional[list] = None,
             level: str = "full", required: Sequence[str] = ()) -> list[dict]:
    """The chunks the field's answer is written from, in document order.

    `required`: passage ids to admit before the ranking fills the rest, most important first (the sources
    of the field's inventory facts, `fact_inventory.sources`); at most FACT_SOURCE_SHARE of the passages.
    With `policy.scope == "body"` and a body (every readable passage outside the appendix) that fits
    `policy.body_chars`, the field reads the whole body plus the appendix passages the packing chose.

    `trace`, when given, is filled with one dict per candidate that was considered for reranking, in
    final ranked order: `{id, rrf_rank, rrf_score, anchor, admitted_by, coverage, rerank_score,
    reserved_for, status}` (see docs/agents/retrieval.md). It costs nothing: no extra model call, only bookkeeping."""
    if level not in RETRIEVAL_LEVELS:
        raise ValueError(f"unknown retrieval level {level!r}; expected one of {RETRIEVAL_LEVELS}")
    structured = level in ("nograph", "full")
    policy = policy or evidence_policy([])
    chunks = corpus.chunks
    eligible = [i for i, c in enumerate(chunks) if c.role not in NON_CONTENT_ROLES and c.type != "picture"]
    if not eligible:
        return []
    eligible_set = set(eligible)
    queries = [question] + FIELD_QUERIES.get(field_name, [])
    lists: list[list[int]] = []

    def top(scores: np.ndarray, n: int) -> list[int]:
        order = np.argsort(-scores)
        return [int(i) for i in order if int(i) in eligible_set and scores[int(i)] > 0][:n]

    if corpus.emb is not None:
        qv = models.embed(queries)
        for v in qv:
            lists.append(top(corpus.emb @ v, CANDIDATES_PER_LIST))
    if level != "dense":
        for q in queries:
            lists.append(top(corpus.bm25.scores(q), CANDIDATES_PER_LIST))
    roles = FIELD_ROLES.get(field_name, []) if structured else []
    role_hits = [i for i in eligible if chunks[i].role in roles]
    if role_hits:
        lists.append(role_hits[:CANDIDATES_PER_LIST])
    table_order: list[int] = []
    if structured and field_name in NUMERIC_FIELDS:
        tables = [i for i in eligible if chunks[i].type == "table"]
        bm = corpus.bm25.scores(" ".join(queries))
        table_order = sorted(tables, key=lambda i: -bm[i])
        lists.append(table_order[:10])

    full = rrf(lists)
    fused = full[:RERANK_POOL]
    fused_rank = {i: (n, sc) for n, (i, sc) in enumerate(fused, 1)}
    # Coverage only matters when the pool cap can cut candidates (a corpus of at most RERANK_POOL
    # chunks is reranked whole).
    cat_rank = (coverage_rankings(field_name, corpus, models, eligible_set)
                if structured and len(eligible) > RERANK_POOL else {})
    admitted: dict[int, str] = {}
    cat_tags: dict[str, list[int]] = {}
    if cat_rank:
        pool, admitted = admit_coverage([i for i, _ in fused], cat_rank)
        cat_tags = coverage_tags(cat_rank)
        all_rank = {i: (n, sc) for n, (i, sc) in enumerate(full, 1)}
        fused_rank = {i: all_rank[i] for i in pool if i in all_rank}
        fused = [(i, all_rank[i][1] if i in all_rank else 0.0) for i in pool]
    table_admitted: dict[int, str] = {}
    if structured and field_name in TABLE_SLOT_FIELDS:      # FYP-128: every table of the field's sections reaches the pool
        all_rank = {i: (n, sc) for n, (i, sc) in enumerate(full, 1)}
        order = [i for i, _ in full] + [i for i in table_order if i not in all_rank]
        pool, table_admitted = admit_tables([i for i, _ in fused], order, chunks, roles)
        if table_admitted:
            fused_rank = {i: all_rank[i] for i in pool if i in all_rank}
            fused = [(i, all_rank[i][1] if i in all_rank else 0.0) for i in pool]
    anchor_roles = ANCHOR_ROLES.get(field_name, []) if structured else []
    anchors = [i for i in eligible if chunks[i].role in anchor_roles][:4]
    index_of = {c.id: i for i, c in enumerate(chunks)}
    must = [index_of[c] for c in dict.fromkeys(required) if index_of.get(c) in eligible_set]
    must = must[:max(1, int(policy.max_chunks * FACT_SOURCE_SHARE))] if must else []
    cand = list(dict.fromkeys([i for i, _ in fused] + anchors + must))
    expanded: dict[int, dict] = {}
    if structured and policy.expansion_cap:
        kg = level == "full"      # nograph keeps the structural hops only
        paths = expand_passages(field_name, [chunks[i].id for i in cand[:6]], corpus_debug(corpus),
                                corpus.mentions if kg else [], corpus.relations if kg else [],
                                list(sources) if kg else [], cap=policy.expansion_cap)
        by_id = {c.id: i for i, c in enumerate(chunks)}
        expanded = {by_id[p['id']]: p for p in paths if p['status'] == 'admitted'}
        cand = list(dict.fromkeys(cand + list(expanded)))
        if expansion_trace is not None:
            expansion_trace.extend(paths)
    if level != "dense" and models.reranker is not None and cand:
        scores = cross_scores(models, question, [rerank_passage(chunks[i].text, chunks[i].section_path) for i in cand])
        ranked = sorted(zip(cand, scores), key=lambda x: -x[1])
    else:
        ranked = [(i, s) for i, s in fused] + [(i, 0.0) for i in cand if i not in dict(fused)]
    # Appendix material (proofs, extra tables) only when the field asks for it.
    if structured and "appendix" not in roles:
        ranked.sort(key=lambda x: chunks[x[0]].role == "appendix")
    # The field's own section first, then everything else by score.
    if anchors:
        top_anchor = [x for x in ranked if x[0] in anchors][:MAX_ANCHORS]
        ranked = top_anchor + [x for x in ranked if x not in top_anchor]

    budget = NUMERIC_CHUNK_BUDGET if field_name in NUMERIC_FIELDS else CHUNK_BUDGET_CHARS
    if policy.name != "legacy":
        budget = policy.chunk_chars
    slots = COVERAGE_SLOTS.get(field_name, {}) if cat_rank else {}
    table_slots = TABLE_SLOTS if structured and field_name in TABLE_SLOT_FIELDS else 0
    table_cap = TABLE_CHUNK_CAP if structured and field_name in TABLE_CAP_FIELDS else 0
    topic_first = ({i for i, _ in ranked if chunks[i].role in roles}
                   if structured and field_name in TOPIC_FIRST_FIELDS else None)
    short_chars = SHORT_PASSAGE_CHARS if policy.name != "legacy" else 0
    chosen, status, reserved = _pack(ranked, chunks, budget, slots, cat_rank,
                                     table_slots=table_slots, table_cap=table_cap, topic_first=topic_first,
                                     max_chunks=policy.max_chunks, allow_oversized=policy.name == "legacy",
                                     short_chars=short_chars, first=must)
    whole: list[int] = []
    if structured and policy.scope == "body":
        body = [i for i in eligible if chunks[i].role != "appendix"]
        if sum(len(chunks[i].text) for i in body) <= policy.body_chars:
            scored = dict(ranked)
            keep = {i for i, _ in chosen if chunks[i].role == "appendix"} | set(body)
            whole = [i for i in body if i not in scored]
            chosen = [(i, scored.get(i, 0.0)) for i in sorted(keep)]
            status.update({i: "chosen" for i in keep})
    displaced: set[int] = set()
    if slots or table_slots or table_cap or topic_first:   # what plain packing would have kept, for the trace
        displaced = {i for i, _ in _pack(ranked, chunks, budget, max_chunks=policy.max_chunks,
                                       allow_oversized=policy.name == "legacy",
                                       short_chars=short_chars)[0]} - {i for i, _ in chosen}
    if trace is not None:
        anchor_set = set(anchors)
        for i, s in ranked:
            rank, rrf_score = fused_rank.get(i, (None, None))
            trace.append({"id": chunks[i].id, "rrf_rank": rank,
                          "rrf_score": None if rrf_score is None else round(rrf_score, 6),
                          "anchor": i in anchor_set,
                          "admitted_by": (f"coverage:{admitted[i]}" if i in admitted
                                          else f"table:{table_admitted[i]}" if i in table_admitted
                                          else "fused" if rank is not None
                                          else "anchor" if i in anchor_set else "fact"),
                          "coverage": [c for c, r in cat_tags.items() if i in r],
                          **({"expansion": expanded[i]} if i in expanded else {}),
                          "rerank_score": round(s, 4) if models.reranker is not None else None,
                          "reserved_for": reserved.get(i),
                          "status": "table_cap" if status.get(i) == "table_cap"
                          else "displaced" if i in displaced and status.get(i) != "chosen"
                          else status.get(i, "max_chunks")})   # never reached: MAX_CHUNKS hit
        for i in whole:     # body passages the ranking never reached: no rank and no score
            trace.append({"id": chunks[i].id, "rrf_rank": None, "rrf_score": None, "anchor": False,
                          "admitted_by": "body", "coverage": [], "rerank_score": None, "reserved_for": None,
                          "status": "chosen"})
    chosen.sort(key=lambda x: chunks[x[0]].order)    # document order reads better
    return [{"id": chunks[i].id, "text": chunks[i].text, "section": chunks[i].section_path,
             "page": chunks[i].page_label, "type": chunks[i].type, "rerank_score": round(s, 4)}
            for i, s in chosen]


def corpus_debug(corpus: Corpus) -> list[dict]:
    """Every chunk of the corpus, for `summary_debug_v2.json`'s `corpus_chunks`: lets a retrieval
    diagnosis run offline, without Neo4j. `section` / `page` are spelled as in `field_contexts`."""
    return [{"id": c.id, "section": c.section_path, "page": c.page_label, "type": c.type,
             "role": c.role, "text": c.text} for c in corpus.chunks]


def retrieve_figures(field_name: str, question: str, corpus: Corpus, models: Models, k: int = 2,
                     trace: list[dict] | None = None, required: Sequence[str] = ()) -> list[dict]:
    """Rank the eligible pictures once; optionally record every candidate and the figure cap.
    `required` (Step 2.1): the charts the field's inventory facts come from (`fact_inventory.sources`), admitted
    first, most important first, whatever their figure type; the ranked pictures fill the rest of the `k`."""
    wanted = set(FIELD_FIGURE_TYPES.get(field_name, []))
    pictures = {c.id: c for c in corpus.chunks if c.type == "picture"}
    must = [pictures[i] for i in dict.fromkeys(required) if i in pictures]
    figs = [c for c in pictures.values() if c.figure_type in wanted and c not in must]
    if not figs and not must:
        return []
    k = max(0, k)
    room = max(0, k - len(must))     # what the ranked pictures may still take
    rerank_scores: dict[str, float] = {}
    bm25_scores: dict[str, float] = {}
    def record(ranked: list[ChunkRec]) -> None:
        if trace is not None:
            trace.extend({"id": c.id, "rerank_score": rerank_scores.get(c.id),
                          "bm25_score": bm25_scores.get(c.id),
                          "status": "chosen" if n < room else "max_figures"} for n, c in enumerate(ranked))

    if figs and models.reranker is not None:
        scores = cross_scores(models, question, [rerank_passage(c.text, c.section_path) for c in figs])
        rerank_scores = {c.id: float(s) for c, s in zip(figs, scores)}
        figs = [c for _, c in sorted(zip(scores, figs), key=lambda x: -x[0])]
        record(figs)
    elif figs:
        bm = corpus.bm25.scores(question)
        idx = {c.id: i for i, c in enumerate(corpus.chunks)}
        bm25_scores = {c.id: float(bm[idx[c.id]]) for c in figs}
        if trace is not None:
            record(sorted(figs, key=lambda c: -bm[idx[c.id]]))
        figs.sort(key=lambda c: -bm[idx[c.id]])
    if must and trace is not None:
        trace.extend({"id": c.id, "rerank_score": None, "bm25_score": None,
                      "status": "fact_source" if n < k else "max_figures"} for n, c in enumerate(must))
    return [{"id": c.id, "text": c.text[:FIGURE_CHARS], "section": c.section_path, "page": c.page_label,
             "type": c.figure_type} for c in (must + figs)[:k]]


# ─────────────────────────────────────────────
# GRAPH CONTEXT
# ─────────────────────────────────────────────
def snapshot_primary(graph: dict, corpus: Corpus) -> tuple[str, str]:
    """(primary model, proposed method) from a saved graph snapshot: detect_primary / detect_proposed
    without Neo4j."""
    entities = graph.get("entities", {}).values()
    primary = primary_from_rows([
        {"name": e["name"], "aliases": e.get("aliases", []), "mentions": e.get("mention_count", 0),
         "degree": sum(e["name"] in (r["src"], r["tgt"]) for r in graph.get("relations", []))}
        for e in entities if e.get("type") == "MODEL"], corpus)
    proposed = proposed_from_rows([
        {"name": e["name"], "aliases": e.get("aliases", []), "type": e.get("type"),
         "mentions": e.get("mention_count", 0)} for e in entities], corpus.title)
    return primary, proposed


def detect_primary(driver, corpus: Corpus) -> str:
    """The paper's own model: named in the title/abstract, then well connected."""
    with driver.session() as s:
        rows = s.run("""
            MATCH (e:Entity {type: 'MODEL'})
            OPTIONAL MATCH (e)-[r]-(:Entity)
            RETURN e.name AS name, coalesce(e.aliases, []) AS aliases,
                   coalesce(e.mention_count, 0) AS mentions, count(r) AS degree
        """).data()
    return primary_from_rows(rows, corpus)


def primary_from_rows(rows: list[dict], corpus: Corpus) -> str:
    if not rows:
        return ""
    title = corpus.title.lower()
    abstract = " ".join(c.text for c in corpus.chunks if c.role == "abstract")[:6000].lower()

    def score(r: dict) -> float:
        forms = [r["name"], *r["aliases"]]
        in_title = any(len(f) > 2 and f.lower() in title for f in forms)
        in_abs = sum(abstract.count(f.lower()) for f in forms if len(f) > 2)
        return 6 * in_title + 1.5 * min(in_abs, 4) + math.log1p(r["degree"]) + 0.3 * math.log1p(r["mentions"])

    best = max(rows, key=score)
    _log.info(f"🎯 Primary model: {best['name']} (score {score(best):.2f})")
    return best["name"]


PROPOSED_TYPES = ("MODEL", "TECHNIQUE")


def detect_proposed(driver, corpus: Corpus) -> str:
    """`proposed_from_rows` over the graph's MODEL and TECHNIQUE entities."""
    with driver.session() as s:
        rows = s.run("""
            MATCH (e:Entity) WHERE e.type IN ['MODEL', 'TECHNIQUE']
            RETURN e.name AS name, coalesce(e.aliases, []) AS aliases, e.type AS type,
                   coalesce(e.mention_count, 0) AS mentions
        """).data()
    return proposed_from_rows(rows, corpus.title)


def proposed_from_rows(rows: list[dict], title: str) -> str:
    """The method the paper proposes when its title names it before a colon ("LoRA: Low-Rank Adaptation
    of …", "STAIR (…): A novel …"): the MODEL or TECHNIQUE entity whose name or alias is exactly that head,
    ignoring case and a parenthesised expansion. `primary_from_rows` picks among models only, so on a
    method paper it returns the model the method is applied to (GPT-3 on the LoRA paper, 2026-11-13), and
    a writer told only that name answered "the excerpts do not cover the core idea" for the method's own
    passages. A word the title merely contains ("attention") is not a head, so it never qualifies.
    "" when the title has no such head or no entity is named by it."""
    head = title.split(":", 1)[0] if ":" in title else ""
    head = " ".join(re.sub(r"\([^)]*\)", " ", head).split()).casefold()
    if len(head) < 2:
        return ""
    named = [r for r in rows if r.get("type") in PROPOSED_TYPES
             and any(" ".join(str(f).split()).casefold() == head for f in [r["name"], *(r.get("aliases") or [])])]
    if not named:
        return ""
    best = max(named, key=lambda r: (r["type"] == "MODEL", r.get("mentions", 0)))
    _log.info(f"🎯 Proposed method (title): {best['name']}")
    return best["name"]


def _q(driver, cypher: str, **params) -> list[dict]:
    with driver.session() as s:
        return s.run(cypher, **params).data()


MAX_FACT_CHUNKS = 6   # source chunks kept per graph fact (a comparison row can span many edges)
# FYP-132: the primary model's SCORED_ON rows are fetched whole (up to SCORE_FACT_POOL) and ranked by
# select_graph_facts; SCORE_FACT_LIMITS (default 6) caps how many of them a field keeps.
SCORE_FACT_FIELDS = ("results", "contributions", "abstract", "conclusion")
SCORE_FACT_POOL = 200
SCORE_FACT_LIMITS = {"results": 20}
MAX_GRAPH_FACTS = 30
# The abstract's headline result: the first HEADLINE_LINES comparison_tables lines (the biggest experiments
# with the primary model), kept unless the chosen chunks already print all of the primary's values in them.
HEADLINE_FIELDS = ("abstract",)
HEADLINE_LINES = 2


class GraphFact(str):
    """
    A graph fact line that remembers the chunks its edges were extracted from (kg_v2's
    `source_chunks`), so a [G#] citation resolves to passages instead of "the graph".
    A str subclass: prompts, dedup and summary_debug's "graph" list see plain text.

    The rest is for `select_graph_facts` (FYP-132): `kind` is "score" (one SCORED_ON row of the
    primary model), "comparison" (a `comparison_tables` line) or "other"; `stated` is what a chosen
    source chunk must also print for the fact to be redundant (a score's value, an entity's name, a
    comparison line's primary values); `dataset` / `setting` / `ev` are a score's benchmark, setting and
    evidence count; `experiment` is `results_core.comparison_key` (metric, dataset, condition) of a score
    or a comparison line; `headline` marks the abstract's headline lines (HEADLINE_FIELDS).
    """
    chunks: tuple[str, ...]
    kind: str
    stated: tuple[str, ...]
    dataset: str
    setting: str
    ev: int
    experiment: tuple[str, ...]
    headline: bool

    def __new__(cls, text: str, chunks=(), *, kind: str = "other", stated: Sequence[str] = (),
                dataset: str = "", setting: str = "", ev: int = 1, experiment: Sequence[str] = (),
                headline: bool = False) -> "GraphFact":
        fact = super().__new__(cls, text)
        flat = [c for c in chunks if isinstance(c, str) and c]   # chunk_00012 sorts in document order
        fact.chunks = tuple(sorted(set(flat)))[:MAX_FACT_CHUNKS]
        fact.kind, fact.dataset, fact.setting = kind, dataset or "", setting or ""
        fact.stated = tuple(str(x) for x in stated if x not in (None, ""))
        try:
            fact.ev = int(ev)
        except (TypeError, ValueError):
            fact.ev = 1
        fact.experiment, fact.headline = tuple(experiment), bool(headline)
        return fact

    def with_chunks(self, chunks, headline: Optional[bool] = None) -> "GraphFact":
        """The same fact with other source chunks (two queries printed the same line)."""
        return GraphFact(str(self), chunks, kind=self.kind, stated=self.stated, dataset=self.dataset,
                         setting=self.setting, ev=self.ev, experiment=self.experiment,
                         headline=self.headline if headline is None else headline)


def _chunks_of(*lists) -> list[str]:
    """Flatten source_chunks values: a list per edge, or a list of lists from collect()."""
    out: list[str] = []
    for x in lists:
        if isinstance(x, str):
            out.append(x)
        elif isinstance(x, (list, tuple)):
            out.extend(_chunks_of(*x))
    return out


def _fmt_pages(pages) -> str:
    return f" (p.{', '.join(str(p) for p in pages[:3])})" if pages else ""


_HEADLINE_COLUMN = re.compile(r"(?:^|[\s/])(?:overall|avg|average|all|total|mean)$", re.IGNORECASE)
_DIRECTION_NOTE = {
    "yes": " (higher is better)",
    "no": " (lower is better)",
    "unknown": " (direction unknown; rows not ranked)",
    "mixed": " (rows disagree on direction; not ranked)",
}


def comparison_tables(driver, primary: str, max_groups: int = 6, max_models: int = 12) -> list[GraphFact]:
    """Group SCORED_ON edges by experiment where the primary model has a value.

    An experiment is (metric, dataset, setting without the row-identity parts): a table row's own
    mode and budget (`Mode=Small`, `Tokens=100`; the edge's `row_setting`) do not split it, so a
    paper's modes and the baselines of one benchmark column share a comparison, each row labelled
    with its identity. The rest of the setting (English / overall, a header condition such as
    `Vision Tokens=64`) must match exactly. Rows are ranked only when every typed row agrees on the
    metric's direction. All of the primary model's rows are kept when a group is cut to `max_models`."""
    rows = _q(driver, """
        MATCH (m:Entity)-[r:SCORED_ON]->(met:Entity)
        RETURN m.name AS model, met.name AS metric, coalesce(r.dataset, '') AS dataset,
               coalesce(r.setting, '') AS setting, coalesce(r.row_setting, '') AS row_setting,
               r.value AS value, coalesce(r.higher_is_better, 'unknown') AS hib,
               coalesce(r.evidence, 1) AS ev,
               coalesce(r.pages, []) AS pages, coalesce(r.source_chunks, []) AS chunks
    """)
    return comparison_lines(rows, primary, max_groups, max_models)


def comparison_lines(rows: list[dict], primary: str, max_groups: int = 6, max_models: int = 12) -> list[GraphFact]:
    """Same condition-bound comparison rendering for live graphs and frozen snapshots."""
    groups = align_rows(rows)
    with_primary = [(k, v) for k, v in groups.items() if any(x["model"] == primary for x in v) and len(v) > 1]
    # biggest first; among equals the headline column (overall / average), then by name: deterministic
    with_primary.sort(key=lambda kv: (-len(kv[1]), not _HEADLINE_COLUMN.search(kv[0][2]), kv[0]))

    def label(v: dict) -> str:
        ident = identity_label(v)
        name = v["model"] + (f" [{ident}]" if ident else "")
        return f"**{name}: {v['value']}**" if v["model"] == primary else f"{name}: {v['value']}"

    lines = []
    for (metric, dataset, condition), vals in with_primary[:max_groups]:
        direction = comparison_direction(vals)
        if direction in ("yes", "no"):
            vals = rank_rows(vals, direction)  # results_core: scientific notation, unparsable values last
        if len(vals) > max_models:
            mine = [v for v in vals if v["model"] == primary]
            others = [v for v in vals if v["model"] != primary][: max(max_models - len(mine), 3)]
            keep = {id(v) for v in (*mine, *others)}
            vals = [v for v in vals if id(v) in keep]
        head = f"{metric}" + (f" on {dataset}" if dataset else "") + (f" [{condition}]" if condition else "")
        lines.append(GraphFact(f"{head}{_DIRECTION_NOTE[direction]}{_fmt_pages(vals[0].get('pages'))}: "
                               + " | ".join(label(v) for v in vals),
                               _chunks_of(*(v.get("chunks") for v in vals)),
                               kind="comparison", dataset=dataset, setting=condition,
                               stated=[v["value"] for v in vals if v["model"] == primary],
                               experiment=(metric, dataset, condition)))
    return lines


def graph_facts(field_name: str, driver, primary: str) -> list[GraphFact]:
    """The pool of fact lines for a field's [G#] evidence, each carrying the chunks its edges came from.
    `select_graph_facts` picks the ones the writer sees."""
    if not primary:
        return []
    p = {"p": primary}
    facts: list[GraphFact] = []
    if field_name in ("architecture", "approach", "contributions", "abstract"):
        for r in _q(driver, """
                MATCH (m:Entity {name: $p})-[r:HAS_COMPONENT]->(c:Entity)
                OPTIONAL MATCH (c)-[r2:HAS_COMPONENT|USES]->(d:Entity)
                RETURN c.name AS comp, collect(DISTINCT d.name)[..5] AS parts,
                       coalesce(r.source_chunks, []) AS chunks, collect(r2.source_chunks) AS part_chunks
                LIMIT 12""", **p):
            facts.append(GraphFact(f"{primary} has component {r['comp']}"
                                   + (f" (which uses/contains: {', '.join(r['parts'])})" if r["parts"] else ""),
                                   _chunks_of(r.get("chunks"), r.get("part_chunks")),
                                   stated=[r["comp"], *r["parts"]]))
        for r in _q(driver, """
                MATCH (m:Entity {name: $p})-[r:USES]->(x:Entity)
                RETURN x.name AS tech, coalesce(x.type, '') AS ty, coalesce(x.mention_count, 0) AS mc,
                       coalesce(r.source_chunks, []) AS chunks
                ORDER BY mc DESC LIMIT 12""", **p):
            facts.append(GraphFact(f"{primary} uses {r['tech']} ({r['ty'].lower().replace('_', ' ')})",
                                   _chunks_of(r.get("chunks")), stated=[r["tech"]]))
    if field_name in ("training", "approach"):
        for r in _q(driver, """
                MATCH (m:Entity {name: $p})-[r:TRAINED_ON]->(d:Entity)
                RETURN d.name AS dataset, coalesce(r.pages, []) AS pages,
                       coalesce(r.source_chunks, []) AS chunks LIMIT 12""", **p):
            facts.append(GraphFact(f"{primary} trained on {r['dataset']}{_fmt_pages(r['pages'])}",
                                   _chunks_of(r.get("chunks")), stated=[r["dataset"]]))
        for r in _q(driver, """
                MATCH (m:Entity {name: $p})-[r:DERIVED_FROM]->(b:Entity)
                RETURN b.name AS base, coalesce(r.setting, '') AS how,
                       coalesce(r.source_chunks, []) AS chunks LIMIT 5""", **p):
            facts.append(GraphFact(f"{primary} derived from {r['base']}" + (f" ({r['how']})" if r["how"] else ""),
                                   _chunks_of(r.get("chunks")), stated=[r["base"]]))
    if field_name == "evaluation":
        for r in _q(driver, """
                MATCH (m:Entity {name: $p})-[r:SCORED_ON]->(met:Entity)
                WITH met.name AS metric, collect(DISTINCT r.dataset) AS ds, collect(r.source_chunks) AS chunks
                RETURN metric, [d IN ds WHERE d <> ''] AS datasets, chunks LIMIT 15""", **p):
            facts.append(GraphFact(f"{primary} is measured with {r['metric']}"
                                   + (f" on {', '.join(r['datasets'][:6])}" if r["datasets"] else ""),
                                   _chunks_of(r.get("chunks")), stated=[r["metric"], *r["datasets"][:6]]))
        for r in _q(driver, """
                MATCH (m:Entity {name: $p})-[r:EVALUATED_ON]->(d:Entity)
                RETURN d.name AS dataset, coalesce(r.source_chunks, []) AS chunks LIMIT 15""", **p):
            facts.append(GraphFact(f"{primary} evaluated on {r['dataset']}", _chunks_of(r.get("chunks")),
                                   stated=[r["dataset"]]))
    if field_name in SCORE_FACT_FIELDS:
        # The whole pool: select_graph_facts ranks it by relevance and keeps SCORE_FACT_LIMITS of it
        # (FYP-132). The order only makes the pool cut deterministic.
        for r in _q(driver, """
                MATCH (m:Entity {name: $p})-[r:SCORED_ON]->(met:Entity)
                RETURN met.name AS metric, r.value AS value, coalesce(r.dataset, '') AS dataset,
                       coalesce(r.setting, '') AS setting, coalesce(r.row_setting, '') AS row_setting,
                       coalesce(r.evidence, 1) AS ev,
                       coalesce(r.pages, []) AS pages, coalesce(r.higher_is_better, 'unknown') AS hib,
                       coalesce(r.source_chunks, []) AS chunks
                ORDER BY ev DESC, metric, dataset, setting LIMIT $n""", n=SCORE_FACT_POOL, **p):
            arrow = {"yes": " (higher is better)", "no": " (lower is better)"}.get(r["hib"], "")
            facts.append(GraphFact(f"{primary} — {r['metric']}{arrow}"
                                   + (f" on {r['dataset']}" if r["dataset"] else "")
                                   + (f" [{r['setting']}]" if r["setting"] else "")
                                   + f": {r['value']}{_fmt_pages(r['pages'])}",
                                   _chunks_of(r.get("chunks")), kind="score", stated=[r["value"]],
                                   dataset=r["dataset"], setting=r["setting"], ev=r.get("ev", 1),
                                   experiment=comparison_key({**r, "model": primary})))
    if field_name in ("comparisons", "results"):
        facts.extend(comparison_tables(driver, primary, max_groups=6 if field_name == "comparisons" else 3))
    if field_name in HEADLINE_FIELDS:
        facts.extend(line.with_chunks(line.chunks, headline=True)
                     for line in comparison_tables(driver, primary, max_groups=HEADLINE_LINES))
    if field_name == "comparisons":
        for r in _q(driver, """
                MATCH (m:Entity {name: $p})-[r1:EVALUATED_ON]->(d:Entity)<-[r2:EVALUATED_ON]-(o:Entity {type: 'MODEL'})
                WHERE o <> m
                RETURN d.name AS dataset, collect(DISTINCT o.name)[..10] AS others,
                       collect(DISTINCT r1.source_chunks) + collect(r2.source_chunks) AS chunks LIMIT 8""", **p):
            facts.append(GraphFact(f"Also evaluated on {r['dataset']}: {', '.join(r['others'])}",
                                   _chunks_of(r.get("chunks")), stated=[r["dataset"], *r["others"]]))
    merged: dict[str, tuple[GraphFact, list[str]]] = {}   # same line from two queries: keep both edges' chunks
    for f in facts:
        merged.setdefault(str(f), (f, []))[1].extend(f.chunks)
    return [f.with_chunks(chunks) for f, chunks in merged.values()]


def evidence_budget(field_name: str, n_figures: int = 1, n_chunks: int = MAX_CHUNKS) -> int:
    """Characters of rendered evidence (`build_evidence`'s text: ids, kinds, section / page headers and
    separators included) a field's prompt carries: chunks, figures and graph facts together. Each
    retrieved figure (at least one) brings its FIGURE_CHARS, so two figures never starve the facts, and
    each chunk or figure block its EVIDENCE_HEADER_CHARS."""
    chunk_budget = NUMERIC_CHUNK_BUDGET if field_name in NUMERIC_FIELDS else CHUNK_BUDGET_CHARS
    n_figures = max(1, n_figures)
    return chunk_budget + FIGURE_CHARS * n_figures + EVIDENCE_HEADER_CHARS * (n_chunks + n_figures) + GRAPH_FACT_CHARS


def snapshot_graph_facts(field_name: str, graph: dict, primary: str) -> list[GraphFact]:
    """Typed relationship evidence from the same immutable graph, with full provenance.
    Comparison formatting/ranking is shared with the Neo4j reader."""
    if not primary:
        return []
    relations = graph.get("relations", [])
    own = [r for r in relations if r.get("src") == primary]
    entities = {e["name"]: e for e in graph.get("entities", {}).values()}
    facts = []
    if field_name in ("architecture", "approach", "contributions", "abstract"):
        for r in [r for r in own if r["type"] == "HAS_COMPONENT"][:12]:
            parts = [p for p in relations if p["src"] == r["tgt"] and p["type"] in ("HAS_COMPONENT", "USES")][:5]
            names = list(dict.fromkeys(p["tgt"] for p in parts))
            facts.append(GraphFact(f"{primary} has component {r['tgt']}"
                                   + (f" (which uses/contains: {', '.join(names)})" if names else ""),
                                   _chunks_of(r.get("source_chunks"), *(p.get("source_chunks") for p in parts)),
                                   stated=[r["tgt"], *names]))
        uses = sorted([r for r in own if r["type"] == "USES"],
                      key=lambda r: -entities.get(r["tgt"], {}).get("mention_count", 0))[:12]
        for r in uses:
            kind = entities.get(r["tgt"], {}).get("type", "").lower().replace("_", " ")
            facts.append(GraphFact(f"{primary} uses {r['tgt']} ({kind})", r.get("source_chunks", []), stated=[r["tgt"]]))
    if field_name in ("training", "approach"):
        for typ, limit in (("TRAINED_ON", 12), ("DERIVED_FROM", 5)):
            for r in [r for r in own if r["type"] == typ][:limit]:
                suffix = (_fmt_pages(r.get("pages")) if typ == "TRAINED_ON"
                          else f" ({r['setting']})" if r.get("setting") else "")
                verb = "trained on" if typ == "TRAINED_ON" else "derived from"
                facts.append(GraphFact(f"{primary} {verb} {r['tgt']}{suffix}", r.get("source_chunks", []), stated=[r["tgt"]]))
    rows = [{"model": r["src"], "metric": r["tgt"], "dataset": r.get("dataset", ""),
             "setting": r.get("setting", ""), "row_setting": r.get("row_setting", ""), "value": r.get("value", ""),
             "hib": r.get("higher_is_better", "unknown"), "ev": r.get("evidence", 1),
             "pages": r.get("pages", []), "chunks": r.get("source_chunks", [])}
            for r in relations if r["type"] == "SCORED_ON"]
    if field_name == "evaluation":
        metrics: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            if row["model"] == primary:
                metrics[row["metric"]].append(row)
        for metric, group in list(metrics.items())[:15]:
            ds = list(dict.fromkeys(r["dataset"] for r in group if r["dataset"]))[:6]
            facts.append(GraphFact(f"{primary} is measured with {metric}" + (f" on {', '.join(ds)}" if ds else ""),
                                   _chunks_of(*(r["chunks"] for r in group)), stated=[metric, *ds]))
        for r in [r for r in own if r["type"] == "EVALUATED_ON"][:15]:
            facts.append(GraphFact(f"{primary} evaluated on {r['tgt']}", r.get("source_chunks", []), stated=[r["tgt"]]))
    if field_name in SCORE_FACT_FIELDS:
        mine = sorted([r for r in rows if r["model"] == primary],
                      key=lambda r: (-r["ev"], r["metric"], r["dataset"], r["setting"]))[:SCORE_FACT_POOL]
        for r in mine:
            arrow = {"yes": " (higher is better)", "no": " (lower is better)"}.get(r["hib"], "")
            facts.append(GraphFact(f"{primary} — {r['metric']}{arrow}"
                                   + (f" on {r['dataset']}" if r["dataset"] else "")
                                   + (f" [{r['setting']}]" if r["setting"] else "") + f": {r['value']}{_fmt_pages(r['pages'])}",
                                   r["chunks"], kind="score", stated=[r["value"]], dataset=r["dataset"],
                                   setting=r["setting"], ev=r["ev"], experiment=comparison_key(r)))
    if field_name in ("comparisons", "results"):
        facts.extend(comparison_lines(rows, primary, max_groups=6 if field_name == "comparisons" else 3))
    if field_name in HEADLINE_FIELDS:
        facts.extend(f.with_chunks(f.chunks, headline=True) for f in comparison_lines(rows, primary, HEADLINE_LINES))
    if field_name == "comparisons":
        for r in [r for r in own if r["type"] == "EVALUATED_ON"][:8]:
            others = [p for p in relations if p["type"] == "EVALUATED_ON" and p["tgt"] == r["tgt"]
                      and p["src"] != primary and entities.get(p["src"], {}).get("type") == "MODEL"][:10]
            if others:
                names = list(dict.fromkeys(p["src"] for p in others))
                facts.append(GraphFact(f"Also evaluated on {r['tgt']}: {', '.join(names)}",
                                       _chunks_of(r.get("source_chunks"), *(p.get("source_chunks") for p in others)),
                                       stated=[r["tgt"], *names]))
    merged: dict[str, tuple[GraphFact, list[str]]] = {}
    for f in facts:
        merged.setdefault(str(f), (f, []))[1].extend(f.chunks)
    return [f.with_chunks(chunks) for f, chunks in merged.values()]


def _headline_setting(setting: str) -> bool:
    """A setting whose condition is the table's headline column ("English / overall; Mode=Small")."""
    return any(_HEADLINE_COLUMN.search(part.strip()) for part in setting.split(";"))


def fact_is_stated(fact: GraphFact, chosen: dict[str, str]) -> bool:
    """A fact the chosen chunks already give: one of its source chunks was chosen and prints what the
    fact says (a score's value, as a number; an entity's name, as a whole word). A value of small
    integers only (≤ 12: "Table 2" would match) is never taken as stated. A comparison line is never
    redundant: its ranking and direction are computed, not printed (FYP-129 reads them). The exception
    is an abstract's headline line, which is there for the primary's values: it is stated when the
    chosen source chunks print all of them."""
    kind = getattr(fact, "kind", "other")
    stated = getattr(fact, "stated", ())
    texts = [chosen[c] for c in getattr(fact, "chunks", ()) if c in chosen]
    if (kind == "comparison" and not getattr(fact, "headline", False)) or not stated or not texts:
        return False
    text = "\n".join(texts)
    if kind in ("score", "comparison"):
        value = " ".join(stated)
        want = evidence_numbers(value)
        if kind == "score" and not re.search(r"\d\.\d", value) and all(n.isdigit() and int(n) <= 12 for n in want):
            return False      # "5.00" is a value, "5" may be a table number
        return bool(want) and want <= evidence_numbers(text)
    return all(re.search(rf"(?<!\w){re.escape(s)}(?!\w)", text, re.IGNORECASE) for s in stated)


def select_graph_facts(field_name: str, facts: Sequence[GraphFact], chunks: Sequence[dict],
                       figures: Sequence[dict] = (), candidates: Sequence[dict] = (),
                       dropped: Optional[list] = None, *, policy: Optional[EvidencePolicy] = None) -> list[GraphFact]:
    """The graph facts a field's writer sees, within the field's evidence budget (FYP-132).

    1. A fact the chosen chunks already state is dropped (`fact_is_stated`).
    2. The rest are ranked: comparison lines first (for the abstract, its headline lines), then by the rerank score of the fact's best source
       chunk (`candidates`: retrieve's trace, scored against the field question), so a fact from a
       relevant passage that did not fit the chunk budget comes before one from a passage the field
       never ranked; ties go to the table's headline column, then the headline benchmark (the dataset
       with the most score facts), then the evidence count, then the pool order.
    3. They fill what the rendered chunks and figures (`build_evidence`, headers included) leave of
       `evidence_budget`, in rank order (a fact that does not fit is skipped, a shorter one may still
       fit), with at most SCORE_FACT_LIMITS score facts and MAX_GRAPH_FACTS in all. Each fact costs
       exactly what it adds to the rendered evidence, so the final text never exceeds the budget unless
       the chunks and figures alone already do. A score whose value a kept comparison line of the same
       experiment already prints is left out ("in_line").

    For the abstract (HEADLINE_FIELDS), once its headline lines are in the pool, a score of another
    experiment is left out ("not_headline"): its free slots stay empty.

    `dropped`, when given, gets `{"text", "reason"}` per fact left out ("stated", "not_headline",
    "in_line", "limit", "budget")."""
    chosen = {c["id"]: c.get("text", "") for c in chunks}
    rerank = {c["id"]: c.get("rerank_score") or 0.0 for c in candidates if c.get("id")}
    scores = [f for f in facts if getattr(f, "kind", "") == "score"]
    datasets = Counter(f.dataset for f in scores if f.dataset)
    headline_ds = datasets.most_common(1)[0][0] if datasets else ""     # ties: the first seen

    def note(f: GraphFact, reason: str) -> None:
        if dropped is not None:
            dropped.append({"text": str(f), "reason": reason})

    # The abstract's headline experiments, whether their lines are kept or already stated by its chunks:
    # once they are there, a score row of any other experiment (a per-category breakdown, a dev-set
    # ablation) is left out rather than spent on a free slot (SCORE_FACT_LIMITS is a maximum).
    headline = ({tuple(f.experiment) for f in facts if getattr(f, "headline", False) and f.experiment}
                if field_name in HEADLINE_FIELDS else set())
    pool: list[tuple[int, GraphFact]] = []
    for n, f in enumerate(facts):
        if fact_is_stated(f, chosen):
            note(f, "stated")
        elif headline and getattr(f, "kind", "") == "score" and tuple(f.experiment) not in headline:
            note(f, "not_headline")
        else:
            pool.append((n, f))

    def key(item: tuple[int, GraphFact]) -> tuple:
        n, f = item
        kind = getattr(f, "kind", "other")
        best = max((rerank.get(c, 0.0) for c in getattr(f, "chunks", ())), default=0.0)
        return (kind != "comparison", -best,
                kind == "score" and not _headline_setting(f.setting),
                kind == "score" and f.dataset != headline_ds,
                -getattr(f, "ev", 1), n)

    rendered = len(build_evidence(list(chunks), list(figures), [])[0])
    room = evidence_budget(field_name, len(figures), len(chunks)) - rendered
    if policy and policy.name != "legacy":
        room = policy.chunk_chars + GRAPH_FACT_CHARS + FIGURE_CHARS * len(figures) - rendered
    limit = SCORE_FACT_LIMITS.get(field_name, 6)
    kept: list[GraphFact] = []
    n_scores = 0
    in_lines: dict[tuple, set[str]] = {}       # experiment → the primary values its kept line prints
    for _, f in sorted(pool, key=key):
        is_score = getattr(f, "kind", "") == "score"
        experiment = tuple(getattr(f, "experiment", ()))
        if is_score and experiment in in_lines and evidence_numbers(" ".join(f.stated)) <= in_lines[experiment]:
            note(f, "in_line")
            continue
        if len(kept) >= MAX_GRAPH_FACTS or (is_score and n_scores >= limit):
            note(f, "limit")
            continue
        # what build_evidence adds for it: the "\n\n" separator (none before a first block) and its line
        cost = (2 if rendered or kept else 0) + len(f"[G{len(kept) + 1}] {f}")
        if cost > room:
            note(f, "budget")
            continue
        kept.append(f)
        room -= cost
        n_scores += is_score
        if getattr(f, "kind", "") == "comparison" and experiment:
            in_lines.setdefault(experiment, set()).update(evidence_numbers(" ".join(f.stated)))
    return kept


# ─────────────────────────────────────────────
# GENERATION + VERIFICATION
# ─────────────────────────────────────────────
FIELD_SYSTEM = """You are a precise scientific summarizer.
Answer the question about the paper using ONLY the evidence provided.
- Be specific: name models, datasets and metrics, and give numbers exactly as they appear in the evidence.
- Attach each number to the model, setting and metric of its own table row / sentence. When comparing,
  respect the metric's direction (↑/↓, "higher/lower is better"): a lower score is better only if lower is better.
- End every sentence with the ids of the evidence it relies on, e.g. [E2] or [E1][G3].
- The evidence is a set of excerpts, not the whole paper. If it does not cover part of the question,
  say that the excerpts do not cover it — never claim the paper itself lacks it, and never guess.
- Write 3-5 sentences of plain prose. No bullet points, no headings."""

# The absence rule (docs/design/summary_fact_recall_analysis.md, G3). `legacy` keeps FIELD_SYSTEM's wording, the
# prompt its runs were recorded with. Under `plan/1` the writer is asked for no sentence about what the
# excerpts lack: on five benchmark papers (2026-11-13) 16 of the 29 statements the judge marked unsupported
# were such sentences ("do not cover the training stages" beside a Training section), three LoRA fields were
# refusals with 13,000 characters of evidence, and the sentences repeat the contract's own list of parts.
# `shared-190/1` has its own wording (FYP-175).
_ABSENCE_RULE = "If it does not cover part of the question,\n  say that the excerpts do not cover it"
_PLAN_ABSENCE_RULE = ("Answer from what it states and leave out\n  what it does not: write no sentence about what "
                      "the excerpts lack. Only when nothing in it answers the\n  question, say so in one sentence")
_SHARED_ABSENCE_RULE = ("Do not spend words on optional absent details;\n  never claim absence of a fact present "
                        "in evidence")
_CONTRACT_ABSENCE_RULE = ("If the evidence leaves one of the three out, say the excerpts do not cover it;\n"
                          "never fill the gap with a guess.")
_PLAN_CONTRACT_ABSENCE_RULE = ("If the evidence leaves one of the three out, leave it out without mentioning it;\n"
                               "never fill the gap with a guess.")
_SHARED_CONTRACT_ABSENCE_RULE = "Omit optional absent details; never fill a gap with a guess."
assert _ABSENCE_RULE in FIELD_SYSTEM

# `claims/1` (FYP-203, `V2_FACT_CLAIMS=on`, plan contracts only): the writer kept a fact's values and dropped what
# they mean. On Attention (2026-11-18) 26 of 28 missed reference facts were stated in part: "N = 6, d_model = 512"
# without the encoder's two sub-layers, "Adam, warmup_steps = 4000" without the schedule's shape. FIELD_SYSTEM's
# "give numbers exactly" and the contracts' setting lists asked for values; these lines ask for the rest too, in
# every field, planned facts or not. `legacy` and `shared-190/1` keep their recorded wording.
_SPECIFIC_RULE = "- Be specific: name models, datasets and metrics, and give numbers exactly as they appear in the evidence."
_CLAIMS_RULE = ("- State each fact whole: with its values, give what the evidence attaches to them (the mechanism, the\n"
                "  condition or setting, what it is compared with, the formula). Values listed without what they mean\n"
                "  are not a summary.")
assert _SPECIFIC_RULE in FIELD_SYSTEM
_CLAIMS_CONTRACT_EDITS = (
    ("3. The design choices that set it apart, briefly.",
     "3. How the main components work (the mechanism, with its formula when the evidence gives one) and\n"
     "   the design choices that set it apart."),
    ("3. Implementation details: optimiser, learning rate, batch size, epochs or steps, hardware and\n"
     "   parallelism, if present.",
     "3. Implementation details: optimiser, learning rate and the shape of its schedule, batch size, epochs\n"
     "   or steps, hardware and parallelism, and where each regularisation is applied,\n   if present."),
)

# Field-specific answer contracts (appended to FIELD_SYSTEM; `length` replaces its 3-5 sentence rule).
# The training answer used to spend its sentences repeating the architecture and dropped the dataset
# counts that sat in its evidence (FYP-35); results, comparisons and architecture answers dropped the
# reference rows, ablations and configuration sizes their evidence held (FYP-67). `checklist` names the
# evidence lines `evidence_checklist` lifts into the prompt. Generic: no paper terms.
# See docs/design/training_contract.md and docs/design/writer_contracts.md.
_SAME_ROW_RULES = """Keep every number with its own row (model, mode, size, setting) and column (metric), copied
exactly. Never put values measured under different conditions, metrics or datasets into one comparison,
and never compute totals or averages yourself. Name each value by the column header the evidence gives
it; never rename a symbol or a metric. A variant of the main system (for example one without a
component) is an ablation, not a baseline. Describe a difference only by its direction, given the
metric's direction (higher or lower, better or worse); never call two different values comparable."""
FIELD_CONTRACTS: dict[str, dict[str, Any]] = {
    "training": {
        "checklist": "counts",
        "max_words": 150,
        "max_sentences": 7,
        "length": "Write 5-7 sentences of plain prose and at most 150 words in total. No bullet points, no headings.",
        "contract": """
For this question, cover only what the evidence states, in this order:
1. The training procedure: the stages, what is trained (or frozen) in each stage, and on which data.
2. The data: every dataset or source with its size, its language or domain split, the mixture
   proportions and the sequence length. Keep each count with the dataset and stage it belongs to,
   with its own unit, copied exactly (no rounding, no merging of counts, no totals you compute).
3. Implementation details: optimiser, learning rate, batch size, epochs or steps, hardware and
   parallelism, if present. Keep training settings apart from inference or generation settings
   (hardware, runtime or models used to produce outputs); mention those only as inference.
Do not describe the model architecture again (it has its own question); name a component only to
say what is trained. If the evidence leaves one of the three out, say the excerpts do not cover it;
never fill the gap with a guess. A CHECKLIST of count-bearing sentences may follow the evidence: use
the ones that answer the question, and cite the evidence id they come from.""",
    },
    "architecture": {
        "checklist": "config",
        "max_words": 150,
        "max_sentences": 6,
        "length": "Write 4-6 sentences of plain prose and at most 150 words in total. No bullet points, no headings.",
        "contract": """
For this question, cover only what the evidence states, in this order:
1. The main components, in the order data flows through them, and the role of each.
2. The sizes of the default configuration, named as in the evidence (for example "base"): number of
   layers or blocks, model or hidden dimension, attention heads, feed-forward or intermediate size,
   parameter count, input resolution or token counts, whichever the evidence gives.
3. The design choices that set it apart, briefly.
Do not report results or scores (they have their own question). Copy each size exactly with the
name or symbol the evidence uses for it (a column header such as "d_ff" or "P_drop" keeps that
meaning), and never mix values from different configurations. If the evidence gives no sizes, leave
point 2 out without mentioning it. A CHECKLIST of configuration lines may follow the evidence:
use the ones that answer the question, and cite the evidence id they come from.""",
    },
    # Without a contract the evaluation answer listed scores (281 words, 2026-11-12 ensemble run) and left
    # out the protocol: what is held out, which metric is primary, how predictions are made.
    "evaluation": {
        "max_words": 170,
        "max_sentences": 7,
        "length": "Write 4-7 sentences of plain prose and at most 170 words in total. No bullet points, no headings.",
        "contract": """
For this question, describe how the paper evaluates, not what it scores, in this order:
1. The benchmarks or datasets: which is the main one and which are additional, what each contains and
   its size, and how it is split: which part is trained on and which is held out for testing.
2. The metrics, saying which metric is the primary one when the evidence says so.
3. The procedure: how predictions are produced and scored (for example test-time augmentation,
   averaged checkpoints, decoding settings, cross-validation, human or model judges), and the groups
   of experiments run (baselines trained for comparison, ablations, further datasets, breakdowns).
Do not report scores or which system wins (results and comparisons have their own questions).
If the evidence leaves one of the three out, say the excerpts do not cover it;
never fill the gap with a guess.""",
    },
    "results": {
        "checklist": "rows",
        "max_words": 170,
        "max_sentences": 7,
        "length": "Write 5-7 sentences of plain prose and at most 170 words in total. No bullet points, no headings.",
        "contract": f"""
For this question, report the outcomes the evidence states, most important first:
1. The headline result: the main system's score on its main benchmark or dataset, with the metric, its
   unit and the condition it was measured under (mode, model size, setting, budget or category).
2. What that score stands against: the strongest baseline, and any human, reference or upper-bound row,
   on the same metric and condition.
3. The key ablation: the full system's value and the value without the removed component, on the
   same metric and condition, naming what was removed.
Leave point 2 or 3 out, without mentioning it, when the evidence has no such row.
4. Other main outcomes (efficiency, cost, human ratings) as space allows.
{_SAME_ROW_RULES}
Do not restate the abstract or the architecture. Not every table cell fits: choose the central rows (the
full tables are reported separately). A CHECKLIST of table rows may follow the evidence: state the values
of its human or reference rows and its ablation rows, each next to the main system's value on the same
metric, and cite the evidence id they come from.""",
    },
    "comparisons": {
        "checklist": "rows",
        "max_words": 170,
        "max_sentences": 7,
        "length": "Write 5-7 sentences of plain prose and at most 170 words in total. No bullet points, no headings.",
        "contract": f"""
For this question, cover only what the evidence states, in this order:
1. Which approaches the main system is compared with, grouped by kind (for example earlier methods,
   commercial systems, simplified variants of the main system), named as in the evidence.
2. For the main metrics: the main system's value next to the strongest competitor's, and any human,
   reference or upper-bound row, each on the same metric and condition. Say where the main system
   loses or ties as well as where it wins. Leave out a reference row, without mentioning it, when
   the evidence has none.
3. Trade-offs the evidence states (cost, tokens, speed, size), with their values.
4. Variants of the main system the evidence compares (ablations, model or setting variations): what
   changing each one does to the main metric, by direction, with the values, as space allows.
{_SAME_ROW_RULES}
A CHECKLIST of table rows may follow the evidence: state the values of its human or reference rows next
to the main system's value on the same metric, and cite the evidence id they come from.""",
    },
}


# `plan/1` (the default): a contract field's limits grow with what its evidence asks it to keep, the
# required FACT PLAN facts (else the CHECKLIST lines): PLAN_WORDS_BASE + PLAN_WORDS_PER_ITEM words per item,
# 2 + one sentence per two items, never below the field's legacy caps nor above PLAN_MAX_*. With a flat
# 150-word cap the Attention run (2026-11-13) cut the optimiser sentence from training, the head and
# feed-forward sizes from architecture and the base-model row from comparisons, and the one rewrite could not
# fit them back without dropping others. See docs/design/writer_contracts.md.
CONTRACT_VERSIONS = ("plan/1", "plan/2", "legacy", "shared-190/1")
# `plan/2` (FYP-207, opt-in) is `plan/1` with load-sized limits (`size_fields`); both have the plan prompt rules.
PLAN_CONTRACTS = ("plan/1", "plan/2")
DEFAULT_CONTRACT = "plan/2"  # since Step 2.1 (2026-12-06); plan/1 and legacy stay selectable
PLAN_WORDS_BASE, PLAN_WORDS_PER_ITEM, PLAN_MAX_WORDS, PLAN_MAX_SENTENCES = 40, 18, 260, 10
# A field without a contract (problem, approach) whose evidence gives a FACT PLAN: FIELD_SYSTEM's 3-5 sentences,
# read as 120 words, grown like a contract field's. Without limits the plan had no room: on Attention the
# approach answer was 87 words in 3 sentences for an evidence that holds five separate points.
FREE_FIELD_WORDS, FREE_FIELD_SENTENCES = 120, 5


def fact_claims_on() -> bool:
    """`claims/1` applies (FYP-203): `V2_FACT_CLAIMS=on` under a plan contract. `legacy` and `shared-190/1` keep
    their recorded plan, check and wording."""
    return claims_version() != "off" and contract_version() in PLAN_CONTRACTS


def contract_version() -> str:
    version = os.getenv("V2_SUMMARY_CONTRACT") or DEFAULT_CONTRACT
    if version not in CONTRACT_VERSIONS:
        raise ValueError(f"V2_SUMMARY_CONTRACT must be one of {', '.join(CONTRACT_VERSIONS)}")
    return version


def field_contract(field_name: str, items: int = 0, free: bool = False, words: Optional[int] = None) -> dict:
    """A field's answer contract and limits. `legacy`: the fixed field caps (replay); `plan/1`: those caps
    grown for `items` facts to keep (`writer_contract`), and a field without a contract that has plan
    requirements (problem, approach), or whose plan comes from the fact inventory (`free`), gets
    FREE_FIELD_WORDS / FREE_FIELD_SENTENCES grown the same way when it has items; `plan/2`: with `words` (the
    field's share of the summary budget, `size_fields`), every SUMMARY_SCHEMA field gets that many words and
    one sentence per LOAD_WORDS_PER_SENTENCE, else the `plan/1` limits; `shared-190/1`: the opt-in comparison
    contract."""
    version = contract_version()
    spec = FIELD_CONTRACTS.get(field_name, {})
    sized = version == "plan/2" and words is not None and field_name in SUMMARY_SCHEMA
    if version in PLAN_CONTRACTS and not spec and (sized or (items and (free or field_name in FIELD_REQUIREMENTS))):
        spec = {"max_words": FREE_FIELD_WORDS, "max_sentences": FREE_FIELD_SENTENCES, "contract": "",
                "length": f"Write 3-{FREE_FIELD_SENTENCES} sentences of plain prose and at most {FREE_FIELD_WORDS} "
                          "words in total. No bullet points, no headings."}
    if version == "legacy" or (version in PLAN_CONTRACTS and not spec):
        return spec
    if version in PLAN_CONTRACTS:
        if sized and words is not None:
            fewest = re.search(r"(\d+)-\d+ sentences", spec["length"])
            sentences = max(int(fewest.group(1)) if fewest else 1, -(-words // LOAD_WORDS_PER_SENTENCE))
        else:
            words = min(PLAN_MAX_WORDS, max(spec["max_words"], PLAN_WORDS_BASE + PLAN_WORDS_PER_ITEM * items))
            sentences = min(PLAN_MAX_SENTENCES, max(spec["max_sentences"], 2 + -(-items // 2)))
        length = re.sub(r"(\d+)-\d+ sentences", lambda m: f"{m.group(1)}-{sentences} sentences", spec["length"])
        length = re.sub(r"at most \d+ words", f"at most {words} words", length)
        return {**spec, "version": version, "items": items, "max_words": words, "max_sentences": sentences,
                "length": length}
    if field_name not in SUMMARY_SCHEMA:
        return spec
    return {**spec, "version": version, "max_words": 190, "max_sentences": 7, "min_sentences": 3,
            "length": "Write ONE paragraph, 3-7 sentences of plain prose and at most 190 words in total. "
                      "No bullet points, no headings. Use the word budget for supported facts; do not add filler.",
            "contract": spec.get("contract", "")}


def checklist_values(checklist: str) -> int:
    """A CHECKLIST's items: one per value of a table-row line ("- [E6] Model — BLEU: 28.4; FLOPs: 2.3e19" is
    two) and one per other line."""
    return sum(line.partition(" — ")[2].count(";") + 1 for line in checklist.splitlines() if line.strip())


def writer_contract(field_name: str, plan: Sequence[PlannedFact] = (), checklist: str = "",
                    words: Optional[int] = None) -> dict:
    """`field_contract` sized for this answer: its required planned facts, else its CHECKLIST items
    (`checklist_values`). A plan of statements only (results, comparisons: the points the prose makes) asks for
    words besides the CHECKLIST's rows, so both count. `words`: the field's `plan/2` share (`size_fields`)."""
    required = [f for f in plan if f.priority == "required"]
    rows = checklist_values(checklist)
    if required and all(f.claim and f.claim.kind == "statement" for f in required):
        return field_contract(field_name, len(required) + rows, words=words)
    return field_contract(field_name, len(required) or rows, free=any(f.requirement == PAPER_FACT for f in plan),
                          words=words)


# FYP-207, `plan/2`: the summary budget split by fact load. Under `plan/1` a field's limits come from its FACT
# PLAN alone, so a field whose plan misses facts also gets few words: LoRA (2026-11-19) wrote results, 21
# reference facts, in 141 words and training, 7 facts, in 84, while abstract, contributions, implications and
# conclusion (8 reference facts) took 431 words without limits. `plan/2` gives every field LOAD_FLOOR_WORDS
# and shares the rest of the budget by `fact_load`, never above LOAD_CEILING_WORDS, before any field is
# written. A field's load is what its evidence asks it to keep, never the ground truth.
LOAD_FLOOR_WORDS = 95       # half a SUMMARY_WORD_SHARE: three or four sentences, so a one-fact field still reads
LOAD_CEILING_WORDS = 380    # two shares: no field takes more than two chatbot answers' words
LOAD_UNPLANNED = 2          # facts every field may state that no plan or CHECKLIST lists
LOAD_WORDS_PER_SENTENCE = 20


def fact_load(plan: Sequence[PlannedFact] = (), checklist: str = "") -> int:
    """The facts a field's evidence asks it to keep: its FACT PLAN's facts (required and optional; from the fact
    inventory when that is on) or its CHECKLIST values (`checklist_values`), whichever is more, as the two list
    the same table values at different grain, plus LOAD_UNPLANNED. Reference-free: plan and evidence only. A plan of
    inventory facts (PAPER_FACT) counts alone: `field_prompt` then leaves the CHECKLIST out of the prompt."""
    rows = 0 if plan and plan[0].requirement == PAPER_FACT else checklist_values(checklist)
    return max(len(plan), rows) + LOAD_UNPLANNED


def size_fields(loads: Mapping[str, int], budget: int, floor: int = LOAD_FLOOR_WORDS,
                ceiling: int = LOAD_CEILING_WORDS) -> dict[str, int]:
    """`budget` words split over `loads`' fields: `floor` each, the rest in proportion to the load, no field
    above `ceiling` (what a capped field would take goes to the others). Whole words, rounded down, so the
    total never passes `budget` while it holds a `floor` for every field; below that each field still gets
    `floor`, and the total passes `budget`."""
    sizes: dict[str, int] = {}
    open_ = dict(loads)
    left = budget
    while open_:
        room = max(0, left - floor * len(open_))
        total = sum(open_.values())
        share = {f: floor + (room * load / total if total else room / len(open_)) for f, load in open_.items()}
        capped = {f for f, w in share.items() if w > ceiling}
        if not capped:
            sizes.update({f: int(w) for f, w in share.items()})
            break
        for f in capped:
            sizes[f] = ceiling
            left -= ceiling
            del open_[f]
    return {f: sizes[f] for f in loads}


def load_sizing(loads: Mapping[str, int], budget: int) -> dict:
    """The `plan/2` record (debug `field_sizing`): each field's `fact_load` and its `size_fields` size from
    `budget` (0, the FYP-204 growth off: SUMMARY_WORD_SHARE per SUMMARY_SCHEMA field), less a SUMMARY_WORD_SHARE
    for each SUMMARY_SCHEMA field not in `loads` (a `--field` run sizes its field against its own share)."""
    total = budget or SUMMARY_WORD_SHARE * len(SUMMARY_SCHEMA)
    own = total - SUMMARY_WORD_SHARE * sum(1 for f in SUMMARY_SCHEMA if f not in loads)
    return {"version": "plan/2", "budget": total, "floor": LOAD_FLOOR_WORDS, "ceiling": LOAD_CEILING_WORDS,
            "unplanned": LOAD_UNPLANNED, "loads": dict(loads), "sizes": size_fields(loads, own)}


def plan_write_order(schema: Mapping[str, str], loads: Mapping[str, int]) -> list[tuple[str, str]]:
    """Under `plan/2`, write low-load fields before dense fields so any words the short fields do not spend
    become `spare_words` (`summary_room`) for the dense technical fields, while output stays in `schema` order."""
    order = {name: i for i, name in enumerate(schema)}
    return sorted(schema.items(), key=lambda kv: (loads.get(kv[0], 0), order[kv[0]]))


# FYP-204: the summary-wide word budget. The length cap used to drop any sentence beyond a field's limits that
# stated no planned fact, even a true reference fact the FACT PLAN did not list (Attention 2026-11-18: the WSJ
# parsing F1 91.3 / 92.7 sentence from comparisons; with Sonnet the decoder's "N = 6 identical layers" sentence,
# gt-009). Under `plan/1` a field may now grow past its limits by sentences that state a fact no kept sentence
# states, into the words the summary has left: SUMMARY_WORD_SHARE (the shared-190/1 ceiling a chatbot gets) for
# every field, less what the earlier fields used and the shares of the fields still to write.
SUMMARY_WORD_SHARE = 190


def summary_word_budget() -> int:
    """`V2_SUMMARY_WORD_BUDGET` (words, citations not counted; 0 turns the growth off), by default
    SUMMARY_WORD_SHARE for each field of SUMMARY_SCHEMA."""
    raw = os.getenv("V2_SUMMARY_WORD_BUDGET")
    try:
        budget = SUMMARY_WORD_SHARE * len(SUMMARY_SCHEMA) if raw in (None, "") else int(raw)
    except ValueError:
        budget = -1
    if budget < 0:
        raise ValueError("V2_SUMMARY_WORD_BUDGET must be 0 (off) or a positive number of words")
    return budget


def with_spare(spec: dict, budget_left: Optional[int]) -> dict:
    """`spec` plus `spare_words`, the room a `plan/1` / `plan/2` field may grow into for sentences that state facts no kept
    sentence states (`_keep_distinct`): what `budget_left` (the summary's words not used by the earlier fields
    nor kept for the later ones) holds beyond the field's own `max_words`. Words only: with a spare the sentence
    limit does not bind (Sonnet's 12-word sentences reached the architecture field's 8-sentence limit at 159 of
    its 256 words). Other contracts, and no budget, keep their limits."""
    max_words = spec.get("max_words") or 0
    if budget_left is None or spec.get("version") not in PLAN_CONTRACTS or not max_words or budget_left <= max_words:
        return spec
    return {**spec, "spare_words": budget_left - max_words}


def summary_room(budget: int, field_name: str, written: Mapping[str, str],
                 reserved: Optional[Mapping[str, int]] = None) -> Optional[int]:
    """The words of the summary budget `field_name` may use: `budget` less the `written` answers' words and a
    SUMMARY_WORD_SHARE for each other SUMMARY_SCHEMA field not written yet (a `--field` run keeps the others'
    shares too), or its `reserved` size under `plan/2` (`size_fields`). None when the budget is off (0)."""
    if not budget:
        return None
    reserved = reserved or {}
    pending = sum(reserved.get(f, SUMMARY_WORD_SHARE) for f in SUMMARY_SCHEMA if f != field_name and f not in written)
    return budget - sum(map(_words, written.values())) - pending


def field_words(size: int, room: Optional[int]) -> int:
    """A `plan/2` field's word limit: its `size_fields` size, less what the earlier fields wrote past theirs (a
    `summary_room` below the size), never below LOAD_FLOOR_WORDS. Room above the size is the FYP-204 spare."""
    return size if room is None else max(min(size, LOAD_FLOOR_WORDS), min(size, room))


def grown_limits(spec: dict) -> tuple[float, float]:
    """The words and sentences an answer may hold: its limits plus the spare (`with_spare`); inf for none."""
    words, sentences = spec.get("max_words") or float("inf"), spec.get("max_sentences") or float("inf")
    spare = spec.get("spare_words", 0)
    return words + spare, float("inf") if spare else sentences


def contract_record(field_name: str, answer: str, spec: Optional[dict] = None) -> dict:
    spec = field_contract(field_name) if spec is None else spec
    words, sentences = _words(answer), len(_answer_sentences(answer))
    max_words, max_sentences = grown_limits(spec)
    failures = []
    if words > max_words:
        failures.append("word_limit")
    if not spec.get("min_sentences", 0) <= sentences <= max_sentences:
        failures.append("sentence_count")
    if re.search(r"\n\s*\n|(?m:^\s*(?:[-*#]|\d+\.)\s)", answer):
        failures.append("plain_paragraph")
    if not answer.strip() or answer.startswith(("Error:", "Insufficient context")):
        failures.append("insufficient_content")
    return {"version": spec.get("version", "legacy"), "words": words, "sentences": sentences,
            **({"max_words": spec["max_words"], "max_sentences": spec["max_sentences"]}
               if spec.get("version") == "plan/2" else {}),
            **({"spare_words": spec["spare_words"]} if spec.get("spare_words") else {}),
            "failures": failures, "valid": not failures}

SYNTHESIS_SYSTEM = f"""You are an expert research analyst summarizing a machine learning paper.
You will receive structured field answers about a paper.
Generate EXACTLY these 4 lines and nothing else:

**Core Claim:** <one sentence>
**Key Method:** <one sentence>
**Best Result:** <one sentence>
**Why It Matters:** <one sentence>

STRICT RULES:
- Each line is ONE sentence maximum
- Preserve all numbers, model names, and benchmark names exactly
- Do NOT copy sentences verbatim from the field answers — compress and restate
- Do NOT add any other content, preamble, or closing statement
- A number followed by "{UNVERIFIED_MARK.strip()}" in the field answers could not be verified: keep that marker right after the number"""

# Abbreviations a sentence split must not break after ("e.g. Wan2.2" is one sentence).
_ABBREV_END = re.compile(r"(?:\be\.g|\bi\.e|\bvs|\bet al|\bFig|\bFigs|\bEq|\bTab|\bSec|\bNo|\bapprox|\bcf)\.$",
                         re.I)
# "Avg." / "Acc." / "Std." …: column headers an answer copies from a table ("an Avg. Duration(s) of 234.36").
# Written with a capital as in the header, and not before a word that opens a new sentence
# ("… reaches the Max. It then stops" is two sentences).
_HEADER_ABBREV_END = re.compile(r"\b(?:Avg|Acc|Std|Min|Max|Num|Params?)\.$")
_SENTENCE_OPENER = re.compile(
    r"(?:The|It|Its|This|These|That|Those|We|Our|They|Their|In|On|At|For|However|A|An|As|By|With|When|While|To|"
    r"Each|All|Both|Here|There|Then|Thus|No|If)\b")
_CITE_ONLY = re.compile(r"\[[EG]\d+(?:\s*,\s*[EG]?\d+)*\]")


def _answer_sentences(text: str) -> list[str]:
    """Split an answer into sentences at '.', '!' or '?' (after any citations) followed by a space
    and a capital or digit, without breaking after abbreviations or inside decimals."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", text.strip())
    out: list[str] = []
    for part in parts:
        prev = re.sub(r"[\u202f\u00a0\u2009]", " ", out[-1]) if out else ""
        if out and (_ABBREV_END.search(prev)
                    or (_HEADER_ABBREV_END.search(prev) and not _SENTENCE_OPENER.match(part))):
            out[-1] = f"{out[-1]} {part}"
        else:
            out.append(part)
    return [p for p in out if p.strip()]


def _words(text: str) -> int:
    # Removing a citation before punctuation must not create a separate "." word.
    return len(re.sub(r"\s+([.,;!?])", r"\1", _CITE_ONLY.sub("", text)).split())


def fit_length(field_name: str, answer: str) -> tuple[str, int]:
    """Enforce a contract's length deterministically: keep whole sentences, in order, while the answer
    stays within `max_words` (citations not counted) and `max_sentences`; the first sentence is always
    kept. The writer ignores word caps in the prompt (FYP-67 live run), and a tight `max_tokens` would
    cut gpt-oss off mid-sentence because its reasoning counts against the limit. The contracts put the
    most important content first, so trimming drops the least important sentences. Returns the answer
    and the number of sentences dropped (`trim_to_length` also returns their text)."""
    kept, dropped = trim_to_length(field_name, answer)
    return kept, len(dropped)


def trim_to_length(field_name: str, answer: str, plan: Sequence[PlannedFact] = (),
                   spec: Optional[dict] = None) -> tuple[str, list[str]]:
    """`fit_length`, returning the dropped sentences themselves (FYP-101: `info["trimmed_text"]`).
    With a FACT PLAN (FYP-126), an answer over the limits keeps the subset of sentences that states the
    most planned facts instead of its head (`_select_sentences`); the dropped ones keep their order.
    `spec`: the answer's limits (`writer_contract`); by default sized from `plan`. With a spare (`with_spare`,
    FYP-204), a dropped sentence that states a fact no kept sentence states comes back (`_keep_distinct`)."""
    spec = writer_contract(field_name, plan) if spec is None else spec
    max_words, max_sentences = spec.get("max_words") or 0, spec.get("max_sentences") or 0
    if not (max_words or max_sentences) or not answer or answer.startswith("Error:"):
        return answer, []
    sentences = _answer_sentences(answer)
    if plan and ((max_words and sum(map(_words, sentences)) > max_words)
                 or (max_sentences and len(sentences) > max_sentences)):
        keep = _select_sentences(sentences, plan, max_words, max_sentences,
                                 keep_first=spec.get("version") != "shared-190/1")
    else:
        keep, total = [], 0
        for i, sent in enumerate(sentences):
            n = _words(sent)
            if spec.get("version") == "shared-190/1" and max_words and total + n > max_words:
                break
            if keep and ((max_words and total + n > max_words) or (max_sentences and len(keep) >= max_sentences)):
                break
            keep.append(i)
            total += n
    keep = _keep_distinct(sentences, keep, spec)
    return " ".join(sentences[i] for i in keep), [s for i, s in enumerate(sentences) if i not in keep]


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", _CITE_ONLY.sub("", text).lower()) if len(w) > 3}


def new_fact(sentence: str, kept: Sequence[str]) -> int:
    """What `sentence` states that none of `kept` does: 2 a value (`number_values`: no table or section
    pointer), 1 a claim (at least EXTEND_MIN_NOVELTY of its content words are new: not a restatement, as for
    `extend_answer`), 0 nothing. A hedge or a remark about what the excerpts lack states nothing."""
    have = " ".join(_CITE.sub("", s) for s in kept)
    return _new_fact(sentence, number_values(have), _content_words(have))


def _new_fact(sentence: str, values: set, words: set[str]) -> int:
    """`new_fact` against the kept sentences' values and content words."""
    plain = _CITE.sub("", sentence)
    if _HEDGE.search(plain) or absence_only(sentence):
        return 0
    if number_values(plain) - values:
        return 2
    own = _content_words(plain)
    return int(bool(own) and len(own - words) >= EXTEND_MIN_NOVELTY * len(own))


def _keep_distinct(sentences: Sequence[str], keep: Sequence[int], spec: dict) -> list[int]:
    """`keep` (indices into `sentences`) plus the dropped sentences that state a fact no kept sentence states
    (`new_fact`), planned or not, while the answer stays within `grown_limits`: a new value first, then a new
    claim, earlier sentences first, each judged against what is kept by then (two phrasings of one fact come
    back once). Without a spare (`with_spare`) nothing comes back. Sorted."""
    kept = sorted(keep)
    if not spec.get("spare_words"):
        return kept
    max_words, _ = grown_limits(spec)
    words = sum(_words(sentences[i]) for i in kept)
    while True:
        have = " ".join(_CITE.sub("", sentences[j]) for j in kept)
        values, content = number_values(have), _content_words(have)
        ranked = [(_new_fact(sentences[i], values, content), -i) for i in range(len(sentences))
                  if i not in kept and words + _words(sentences[i]) <= max_words]
        best = max((r for r in ranked if r[0]), default=None)
        if best is None:
            return kept
        kept = sorted([*kept, -best[1]])
        words += _words(sentences[-best[1]])


# "The excerpts do not provide ...": a sentence about what the evidence lacks, the first to go.
_HEDGE = re.compile(
    r"\b(?:excerpts?|evidence|context|paper)\b[^.]{0,60}\b(?:do(?:es)? not|don't|doesn't|not|no)\b"
    r"|\bnot (?:given|provided|stated|reported|specified|mentioned|covered)\b", re.I)
SELECT_MAX_SENTENCES = 16      # above this, `_select_sentences` is greedy instead of exhaustive
# An answer that *opens* by saying the evidence lacks the answer ("The provided excerpts do not cover the
# main contributions"): flash-lite over-applies FIELD_SYSTEM's absence instruction to broad questions,
# with the paper's own conclusion in its evidence (lora, paper2video runs). Statements about the paper
# ("The paper does not use pre-training") are findings, not refusals.
_REFUSAL_OPENING = re.compile(
    r"^\W*(?:the\s+)?(?:(?:provided|given|available|retrieved)\s+)?(?:excerpts?|evidence|context|passages?)\s+"
    r"(?:do(?:es)?\s+not|don't|doesn't)\s+(?:\w+ly\s+)?"
    r"(?:cover|mention|provide|describe|state|specify|include|contain|address|discuss|detail|list|give|say)\b",
    re.I)


def opens_with_refusal(answer: str) -> bool:
    """True when the answer's first sentence says the excerpts do not cover the question."""
    sentences = _answer_sentences(answer)
    return bool(sentences) and bool(_REFUSAL_OPENING.search(_CITE.sub("", sentences[0])))


# A sentence whose subject is the excerpts and whose verb says they lack something ("Furthermore, the
# provided excerpts do not cover cost, tokens, speed, or size"). It tells the reader about retrieval, not
# about the paper, and it cannot be checked by rule: most repeat the question's or the contract's own list
# of parts (59 distinct ones in 19 saved runs, 2026-11-11 to 2026-11-16). Only "excerpts", the prompt's own
# word, stands alone. "evidence", "passages", "text" and "context" need "provided": they are also a paper's
# words ("the retrieved passages do not contain the answer" is a retrieval paper's finding). Of 98 such
# sentences in 86 saved runs, 89 say "excerpts" and 5 "provided evidence / text"; 4 say a bare "the evidence".
_ABSENCE_SENTENCE = re.compile(
    r"^\W*(?:(?:furthermore|moreover|additionally|similarly|likewise|finally|however|also|overall|in addition)"
    r"\s*,?\s+)?(?:the\s+|these\s+|those\s+)?"
    r"(?:(?:(?:provided|given|available|supplied)\s+)?excerpts?"
    r"|(?:provided|given|available|supplied)\s+(?:evidence|passages?|text|context))\s+"
    r"(?:also\s+)?(?:do(?:es)?\s+not|don't|doesn't)\s+(?:also\s+)?(?:\w+ly\s+)?"
    r"(?:cover|mention|provide|describe|state|specify|include|contain|address|discuss|detail|list|give|say|"
    r"report|identify|name|explain|offer|present)\b", re.I)
# ... unless a finding follows in the same sentence ("…, but they specify the AdamW optimizer [E3]").
_ABSENCE_FINDING = re.compile(
    r"\b(?:but|though|although|however|whereas|while|yet|except|other\s+than|"
    r"beyond\s+(?:noting|stating|showing|mentioning|saying|describing|reporting|indicating))\b", re.I)


def absence_only(sentence: str) -> bool:
    """True when the sentence only says what the excerpts lack: no finding follows in it, and it states no
    value (a sentence with a number is kept: removing a finding costs more than keeping a remark)."""
    plain = _CITE.sub("", sentence)
    match = _ABSENCE_SENTENCE.search(plain)
    return bool(match) and not _ABSENCE_FINDING.search(plain, match.end()) and not number_values(plain)


def drop_absence_sentences(answer: str) -> tuple[str, list[str]]:
    """`answer` without its `absence_only` sentences, and those sentences. An answer that is nothing else
    is returned whole: a refusal is `_refusal_repair`'s to retry, and an empty field would hide it."""
    sentences = _answer_sentences(answer)
    removed = [s for s in sentences if absence_only(s)]
    if not removed or len(removed) == len(sentences):
        return answer, []
    return " ".join(s for s in sentences if s not in removed), removed


def _select_sentences(sentences: list[str], plan: Sequence[PlannedFact], max_words: int,
                      max_sentences: int, prefer_short: bool = False, keep_first: bool = True) -> list[int]:
    """Indices of the sentences to keep, in order: the first sentence, plus the subset within the limits
    that ranks highest on (required facts stated in full, required quantities, optional facts in full,
    optional quantities, fewer hedges, then the earlier sentences, as the contracts put the most important
    content first). A fact counts only with its
    subject, stage, unit and own [E#] (`fact_plan.check_fact`), so a number cited to the wrong id or
    stage earns nothing. Whole sentences only: shortening them is the writer's job (the FACT PLAN, and
    the bounded rewrite in `answer_field`). With `prefer_short`, of two subsets that rank the same on
    facts and hedges, the one with fewer words wins (`combine_answers`, whose pool holds two phrasings of
    the same facts)."""
    from itertools import combinations
    stages = plan_stages(plan)
    hits = [{f.id: frozenset(check_fact(f, [s], stages).matched) for f in plan} for s in sentences]
    words = [_words(s) for s in sentences]
    hedge = [bool(_HEDGE.search(_CITE.sub("", s))) for s in sentences]
    size = {f.id: len(f.parts) for f in plan}
    required = [f.id for f in plan if f.priority == "required"]
    optional = [f.id for f in plan if f.priority == "optional"]

    def score(keep: Sequence[int]) -> tuple:
        got = {fid: frozenset().union(*(hits[i][fid] for i in keep)) for fid in size}
        return (sum(len(got[f]) == size[f] for f in required), sum(len(got[f]) for f in required),
                sum(len(got[f]) == size[f] for f in optional), sum(len(got[f]) for f in optional),
                -sum(hedge[i] for i in keep), -sum(words[i] for i in keep) if prefer_short else 0,
                tuple(i in keep for i in range(len(sentences))))

    def fits(keep: Sequence[int]) -> bool:
        return ((not max_words or sum(words[i] for i in keep) <= max_words)
                and (not max_sentences or len(keep) <= max_sentences))

    first = [0] if keep_first and sentences else []
    rest = range(len(first), len(sentences))
    limit = (max_sentences or len(sentences)) - len(first)
    if len(sentences) <= SELECT_MAX_SENTENCES:
        options = ([*first, *c] for k in range(limit + 1) for c in combinations(rest, k))
        return max((o for o in options if fits(o)), key=score, default=first)
    keep = first
    while True:   # greedy: add the sentence that raises the score most, while it fits
        cands = [sorted([*keep, i]) for i in rest if i not in keep and fits(sorted([*keep, i]))]
        best = max(cands, key=score, default=None)
        if best is None or score(best) <= score(keep):
            return keep
        keep = best


def combine_answers(field_name: str, rewrite: str, draft: str,
                    plan: Sequence[PlannedFact], spec: Optional[dict] = None) -> tuple[str, list[str]]:
    """FYP-133: the sentences of a rewrite that is still over the limits, pooled with the sentences of the
    draft it rewrote, cut to the subset that states the most planned facts (`_select_sentences`, the shorter
    subset when facts tie). A draft sentence that the rewrite repeats word for word is pooled once. Kept
    sentences are ordered by their relative position in their own answer (both follow the contract's order),
    the rewrite's first on ties. Returns the answer and the sentences left out."""
    spec = writer_contract(field_name, plan) if spec is None else spec
    own, old = _answer_sentences(rewrite), _answer_sentences(draft)
    seen = {_CITE_ONLY.sub("", s).strip().lower() for s in own}
    pool = [(s, i / len(own)) for i, s in enumerate(own)]
    pool += [(s, i / len(old)) for i, s in enumerate(old) if _CITE_ONLY.sub("", s).strip().lower() not in seen]
    sentences = [s for s, _ in pool]
    keep = _select_sentences(sentences, plan, spec.get("max_words") or 0, spec.get("max_sentences") or 0,
                             prefer_short=True, keep_first=spec.get("version") != "shared-190/1")
    keep = _keep_distinct(sentences, keep, spec)
    order = sorted(keep, key=lambda i: (pool[i][1], i))
    return " ".join(sentences[i] for i in order), [s for i, s in enumerate(sentences) if i not in keep]


EXTEND_MIN_NOVELTY = 0.35
# A kept sentence may give way only to a rewrite sentence that repeats at least this share of its content words:
# a fuller restatement (Paper2Video's baseline list, 0.54), never an unrelated point (0.00-0.06 on the same runs:
# untracked prose can still be a reference fact).
REPLACE_MIN_COVER = 0.5
# A number standing on its own ("dmodel = 512", "N = 6"), not one inside a name ("Wan2.2", "GPT4.1").
_BARE_NUMBER = re.compile(r"(?<![A-Za-z\d.])\d")


def extend_answer(answer: str, rewrite: str, plan: Sequence[PlannedFact], spec: dict,
                  admit: Optional[Callable[[Sequence[str]], bool]] = None) -> tuple[str, list[str]]:
    """`answer` plus, in the rewrite's order, each rewrite sentence that raises the required facts stated in
    full (or their parts) while the result stays within `spec`'s limits, and is not a restatement: at least
    EXTEND_MIN_NOVELTY of its content words are new to the answer (a paraphrase that only cites another
    passage would count as a fact and say nothing new). `admit(sentences)`, when given, must accept the
    answer with the sentence added (the rewrite gate: no number problem the kept answer did not have).

    A kept sentence stays, with one exception: a sentence that states a required fact in full, but does not
    fit, may take the place of kept sentences that it restates, the longest first. Such a sentence carries no
    value (`carries_value`, no quantity, no number of its own) and no part of a planned fact, and the new
    sentence repeats at least REPLACE_MIN_COVER of its content words: it is said again more fully, not dropped
    (Paper2Video 2026-11-16: comparisons was at its 10-sentence limit, and the rewrite's fuller baseline list
    also named the plan's three baseline categories). Returns the answer and the sentences left out: the
    rewrite's, then the kept sentences replaced."""
    stages = plan_stages(plan)
    required = [f for f in plan if f.priority == "required"]

    def score(sentences: Sequence[str]) -> tuple[int, int]:
        checks = [check_fact(f, sentences, stages) for f in required]
        return sum(c.status == "written" for c in checks), sum(len(c.matched) for c in checks)

    content = _content_words
    max_words, max_sentences = grown_limits(spec)   # a novel sentence may use the spare too (FYP-204)

    def fits(sentences: Sequence[str]) -> bool:
        return sum(map(_words, sentences)) <= max_words and len(sentences) <= max_sentences

    def free(i: int, sentences: Sequence[str], by: str) -> bool:
        sent = sentences[i]
        if carries_value(sent) or quantities(sent) or _BARE_NUMBER.search(_CITE_ONLY.sub(" ", sent)):
            return False
        own = content(sent)
        if not own or len(own & content(by)) < REPLACE_MIN_COVER * len(own):
            return False
        rest = [s for j, s in enumerate(sentences) if j != i]
        return all(set(check_fact(f, sentences, stages).matched) <= set(check_fact(f, rest, stages).matched)
                   for f in plan)

    kept = _answer_sentences(answer)
    original = len(kept)
    left: list[str] = []
    replaced: list[str] = []
    for sent in _answer_sentences(rewrite):
        trial = [*kept, sent]
        new = content(sent)
        novel = bool(new) and len(new - content(" ".join(kept))) >= EXTEND_MIN_NOVELTY * len(new)
        out: list[str] = []
        if novel and not fits(trial) and score(trial)[0] > score(kept)[0]:
            # only the answer's own sentences (the first `original`) make room, never one this loop added;
            # each is checked against what is left, so two that share a part are not both taken out
            base, extra = kept[:original], kept[original:]
            while not fits([*base, *extra, sent]):
                spare = [i for i in range(len(base)) if free(i, [*base, *extra], sent)]
                if not spare:
                    break
                i = max(spare, key=lambda j: _words(base[j]))
                out.append(base.pop(i))
            trial = [*base, *extra, sent]
        if novel and fits(trial) and score(trial) > score(kept) and (admit is None or admit(trial)):
            original -= len(out)
            kept = trial
            replaced += out
        else:
            left.append(sent)
    return " ".join(kept), left + replaced


def field_system(field_name: str, spec: Optional[dict] = None, review: bool = False) -> str:
    """The system prompt for a field: FIELD_SYSTEM, plus the field's contract when it has one (its
    `length` line replaces the generic 3-5 sentence rule). `spec`: the answer's limits (`writer_contract`).
    Under `plan/1` the absence rule asks for no sentence about what the excerpts lack (`_PLAN_ABSENCE_RULE`),
    in every field; `legacy` keeps the recorded wording. A review gets `paper_kind.REVIEW_RULES` instead of
    a contract: the contracts are about the paper's own system."""
    if review:
        raw_spec = FIELD_CONTRACTS.get(field_name)
        base, _, _ = FIELD_SYSTEM.rpartition("\n- Write 3-5 sentences")
        head = f"{base}\n- {raw_spec['length']}" if raw_spec else FIELD_SYSTEM
        return f"{head}\n{paper_kind.REVIEW_RULES}"
    spec = field_contract(field_name) if spec is None else spec
    version = spec.get("version") or contract_version()
    system = FIELD_SYSTEM.replace(_ABSENCE_RULE, _PLAN_ABSENCE_RULE) if version in PLAN_CONTRACTS else FIELD_SYSTEM
    claims = version in PLAN_CONTRACTS and claims_version() != "off"   # `fact_claims_on` for this spec
    if claims:
        system = system.replace(_SPECIFIC_RULE, f"{_SPECIFIC_RULE}\n{_CLAIMS_RULE}")
    if not spec:
        return system
    base, _, _ = system.rpartition("\n- Write 3-5 sentences")
    contract = spec['contract']
    if version in PLAN_CONTRACTS:
        contract = contract.replace(_CONTRACT_ABSENCE_RULE, _PLAN_CONTRACT_ABSENCE_RULE)
    if claims:
        for old, new in _CLAIMS_CONTRACT_EDITS:
            contract = contract.replace(old, new)
    if spec.get("version") == "shared-190/1":
        base = base.replace(_ABSENCE_RULE, _SHARED_ABSENCE_RULE)
        contract = contract.replace(_CONTRACT_ABSENCE_RULE, _SHARED_CONTRACT_ABSENCE_RULE)
        if field_name == "training":
            contract += "\nCover regularization (dropout, label smoothing, weight decay) and hardware/schedule when stated."
    return f"{base}\n- {spec['length']}" + (f"\n{contract}" if contract else "")


_COUNT = re.compile(
    r"\b\d[\d,.]*\s?(?:[KMBkmb]\b|million|billion|thousand|%|percent)"
    r"|\b\d[\d,.]*\s(?:pages?|images?|samples?|examples?|tokens?|epochs?|steps?|nodes?|GPUs?|languages?)\b"
    r"|\b(?:batch size|learning rate|sequence length)\b[^.;]{0,30}\d",
    re.I,
)
_DATA_CONTEXT = re.compile(
    r"\b(?:data|datasets?|corpus|pages?|samples?|examples?|images?|annotations?|tokens?|languages?|mixture|"
    r"accounts?|accounting|epochs?|batch size|learning rate|sequence length|GPUs?|nodes?|trained|training)\b",
    re.I,
)
CHECKLIST_MAX = 10
CHECKLIST_SENTENCE_CHARS = 260
CHECKLIST_ROW_MAX = 8
CHECKLIST_ROW_CHARS = 320
CHECKLIST_HEADINGS = {
    "counts": "CHECKLIST (sentences of the evidence that carry counts)",
    "rows": "CHECKLIST (table rows of the main system, its human / reference rows and its ablations)",
    "config": "CHECKLIST (configuration lines of the evidence)",
}
# Table rows ("label — column: value; ...", doc_utils.linearize_row) worth a results / comparisons answer
# besides the main system's own: references the main system is measured against, and ablated variants.
_REFERENCE_ROW = re.compile(r"\b(?:human\w*|oracle|upper[- ]bound|ground[- ]truth|reference|gold)\b", re.I)
_ABLATION_ROW = re.compile(r"(?<!\w)(?:w/o|without|ablat\w*|remov\w+)(?!\w)", re.I)
_DEFAULT_ROW = re.compile(r"\b(?:base|default|ours|proposed)\b", re.I)
_CONFIG = re.compile(
    r"\b(?:layers?|blocks?|heads?|hidden (?:size|dim\w*)|dimension\w*|d_?model|d_?ff|embedding (?:size|dim\w*)"
    r"|parameters|params|channels|patch size|resolution|vocabulary|context length)\b[^.;\d]{0,20}\d"
    r"|\b\d[\d,.]*\s?[KMB]?\s(?:layers?|blocks?|heads?|parameters|params|channels)\b"
    r"|\b\d[\d,.]*\s?[KMB]\b[^.;\d]{0,15}\b(?:parameters|params)\b|\b\d+-(?:layers?|blocks?|heads?)\b"
    r"|\b[A-Za-z_]\w*\s?=\s?\d",
    re.I,
)
_NOT_A_SIZE = re.compile(r"\b(?:sections?|figures?|fig\.|tables?|eq\.|equations?|appendix)\s*$", re.I)


def _states_a_size(text: str) -> bool:
    """A configuration size ("6 layers", "d_model: 512", "N = 6"), not a cross-reference ("section 3.2")."""
    return any(not _NOT_A_SIZE.search(text[: m.end()].rstrip("0123456789., ")) for m in _CONFIG.finditer(text))


def _evidence_parts(evidence: str) -> Iterator[tuple[str, str, str]]:
    """(E id, kind, body) for each [E#] item of the evidence; kind is "", "figure" or "table"."""
    for part in re.split(r"(?m)^(?=\[[EG]\d+\])", evidence):
        m = re.match(r"\[(E\d+)\]( figure| table)?(?: \([^)\n]*\))?\s*", part)
        if m:
            yield m.group(1), (m.group(2) or "").strip(), part[m.end() :]


def _sentences(body: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.;])\s+(?=[A-Z0-9])", body.replace("\n", " ")) if s.strip()]


def _alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _names_main_system(label: str, primary: str) -> bool:
    """A row label naming the auto-detected main system: "DeepSeek-OCR (Tiny)" for DeepSeek-OCR, or a
    shortened first word ("PaperTalk GPT4.1" for PaperTalker)."""
    main = _alnum(primary)
    if len(main) < 4 or primary.strip().lower() == "unknown":
        return False
    first = _alnum(label.split()[0]) if label.split() else ""
    return main in _alnum(label) or (len(first) >= max(5, 0.75 * len(main)) and main.startswith(first))


def _table_rows(body: str) -> list[str]:
    return [ln.strip() for ln in body.splitlines() if " — " in ln and not ln.startswith("Columns:")]


def evidence_checklist(field_name: str, evidence: str, primary: str = "") -> str:
    """For fields with a contract, the evidence lines the answer is most likely to drop, each with its [E#]:
    - counts (training): sentences with a count (a size with a scale, a percentage, a batch size...) next
      to a data / training word;
    - rows (results, comparisons): table rows of the main system (`primary`), of human / reference /
      upper-bound entries and of ablated variants ("w/o", "without");
    - config (architecture): rows of the default / main configuration, and sentences giving sizes
      (layers, heads, dimensions, parameters, "x = 6").
    Pure text selection from the evidence: no ground truth, no model. Empty when nothing matches."""
    kind = FIELD_CONTRACTS.get(field_name, {}).get("checklist")
    if not kind:
        return ""
    items: list[str] = []
    if kind == "counts":
        for eid, _, body in _evidence_parts(evidence):
            for sent in _sentences(body):
                if _COUNT.search(sent) and _DATA_CONTEXT.search(sent):
                    items.append(f"- [{eid}] {sent[:CHECKLIST_SENTENCE_CHARS]}")
        return "\n".join(items[:CHECKLIST_MAX])
    for eid, part_kind, body in _evidence_parts(evidence):
        if part_kind == "table":
            for row in _table_rows(body):
                label = row.split(" — ", 1)[0]
                if kind == "rows":
                    wanted = bool(
                        _names_main_system(label, primary) or _REFERENCE_ROW.search(label) or _ABLATION_ROW.search(label)
                    )
                else:  # a configuration row: the default / main system's row of a table that lists sizes
                    wanted = bool(_DEFAULT_ROW.search(label) or _names_main_system(label, primary)) and _states_a_size(row)
                if wanted:
                    items.append(f"- [{eid}] {row[:CHECKLIST_ROW_CHARS]}")
        elif kind == "config" and part_kind == "":
            items += [f"- [{eid}] {s[:CHECKLIST_SENTENCE_CHARS]}" for s in _sentences(body) if _states_a_size(s)]
    return "\n".join(list(dict.fromkeys(items))[:CHECKLIST_ROW_MAX])


_CITE = re.compile(r"\s*(?:\[(?:[EG]\d+(?:\s*,\s*[EG]?\d+)*)\])+")
# "1,200" and "1\u202f853" (FYP-130: a thin or no-break gap) are one number. _GROUPED_NUM also joins a plain
# space before three digits ("1 853"); only `unsupported_numbers` uses it, to clear a number, never to flag one.
_NUM_GROUPS = r"(?<![\w.])(?:\d{{1,3}}(?:(?:,|{gap})\d{{3}}(?!\d))+|\d+(?:,\d{{3}})*)(?:\.\d+)?"
_ANSWER_NUM = re.compile(_NUM_GROUPS.format(gap=THIN_GAP))
_GROUPED_NUM = re.compile(_NUM_GROUPS.format(gap=DIGIT_GROUP_GAP))


def build_evidence(chunks: list[dict], figures: list[dict],
                   facts: Sequence[str]) -> tuple[str, dict[str, str | list[str]]]:
    """Evidence text plus ids: E# → its chunk id, G# → the chunk ids its graph edges came from."""
    lines: list[str] = []
    ids: dict[str, str | list[str]] = {}
    for i, c in enumerate(chunks + figures, 1):
        eid = f"E{i}"
        ids[eid] = c["id"]
        meta = ", ".join(x for x in (c.get("section", ""), c.get("page", "")) if x)
        kind = " figure" if c in figures else (" table" if c.get("type") == "table" else "")
        lines.append(f"[{eid}]{kind} ({meta}) {c['text']}")
    for i, f in enumerate(facts, 1):
        ids[f"G{i}"] = list(getattr(f, "chunks", ()))   # [] for a v1 graph (no source_chunks)
        lines.append(f"[G{i}] {f}")
    return "\n\n".join(lines), ids


# The forms a writer drifts to for a citation (gpt-oss-120b, ensemble run of 2026-11-11): "(E3)", "(E1 vs E3)",
# "[ E2 ]", and "[none]" / "[ ]" on a sentence that states a gap. `_CITE` strips only the canonical "[E1]" /
# "[E1, E2]", so anything else reached the reader.
_CITE_SEP = r"\s*(?:,|;|/|&|\band\b|\bvs\.?|\bversus\b)\s*"
_CITE_DASH = r"\s*(?:-|\u2010|\u2011|\u2013|\u2014|\bto\b)\s*"    # "E1-E4", "E1–E4", "E1 to E4"
_CITE_ITEM = rf"[EG]?\d+(?:{_CITE_DASH}[EG]?\d+)?"
_CITE_IDS = rf"[EG]\d+(?:{_CITE_DASH}[EG]?\d+)?(?:{_CITE_SEP}{_CITE_ITEM})*"
_LOOSE_CITE = re.compile(rf"\[\s*({_CITE_IDS})\s*\]")
_PAREN_CITE = re.compile(rf"\(\s*({_CITE_IDS})\s*\)")
# A figure's type label used as a citation: "[METHODOLOGY_FIGURE]".
_FIGURE_TYPE_TAG = re.compile(r"\[[A-Z]{3,}(?:_[A-Z]{2,})+\]")
# "[E1]-[E4]" and "[E1] to [E4]": a range written across two brackets, joined into "[E1-E4]" first.
_SPLIT_RANGE = re.compile(rf"\[\s*([EG]\d+)\s*\]{_CITE_DASH}\[\s*([EG]?\d+)\s*\]")
MAX_CITE_RANGE = 30            # a same-letter range up to this many ids is expanded, a longer one keeps its ends
_EMPTY_CITE = re.compile(r"\s*\[\s*(?:none|n\s*/?\s*a|no\s+(?:evidence|citations?|sources?))?\s*\]", re.I)
_RESIDUAL_MARKER = re.compile(r"[(\[{【<]\s*[EG]\d+[^)\]}】>]{0,24}[)\]}】>]|\[\s*none\s*\]", re.I)


def _cite_ids(group: str) -> list[str]:
    """The ids of a citation group. "E1-E4" (a dash, or "to") is every id from E1 to E4 when it is ascending
    on one letter and at most MAX_CITE_RANGE long; any other range ("E1-G1") keeps its two ends."""
    ids: list[str] = []
    prefix, ranged = "E", False
    for m in re.finditer(r"([EG]?)(\d+)|-|\u2010|\u2011|\u2013|\u2014|\bto\b", group):
        if m.group(2) is None:
            ranged = bool(ids)
            continue
        prefix = m.group(1) or prefix
        if ranged:
            first, last = ids[-1], int(m.group(2))
            if first[0] == prefix and int(first[1:]) < last < int(first[1:]) + MAX_CITE_RANGE:
                ids.extend(f"{prefix}{k}" for k in range(int(first[1:]) + 1, last + 1))
                ranged = False
                continue
        ids.append(prefix + m.group(2))
        ranged = False
    return list(dict.fromkeys(ids))


_PLAN_ID = re.compile(r"\s*\[F\d+(?:\s*,\s*F\d+)*\]")


def _normalise_citations(text: str, known: Optional[Iterable[str]] = None) -> str:
    """gpt-oss tends to emit OpenAI-style 【E1】 / 【E1†L3】 markers — map them to [E1]. It also puts
    zero-width spaces inside or after citations ("[\u200bE2]"), which _CITE would then leave in the
    stripped summary; drop them. "[ E2 ]" and "[E1; E2]" become "[E2]" and "[E1, E2]", a range ("[E1-E4]", "[E1 to E4]", "[E1]-[E4]") becomes the
    group of its ids, and an empty
    "[none]" / "[ ]" is removed. With `known` (the evidence ids of this answer), a parenthesised group
    of those ids, "(E3)" or "(E1 vs E3)", is a citation too; without it, or for an id the evidence
    does not have, the parentheses are left as written (they may be the paper's own label)."""
    text = re.sub(r"[\u200b\u200c\u200d\u2060\ufeff]", "", text or "")
    text = re.sub(r"【\s*([EG]\d+)[^】]*】", r"[\1]", text)
    text = _PLAN_ID.sub("", text)   # a FACT PLAN id ("[F3]") copied as a citation: not evidence
    text = _FIGURE_TYPE_TAG.sub("", text)
    text = _SPLIT_RANGE.sub(lambda m: f"[{m.group(1)}-{m.group(2)}]", text)
    text = _LOOSE_CITE.sub(lambda m: f"[{', '.join(_cite_ids(m.group(1)))}]", text)
    if known is not None:
        ids = set(known)
        text = _PAREN_CITE.sub(lambda m: f"[{', '.join(_cite_ids(m.group(1)))}]"
                               if set(_cite_ids(m.group(1))) <= ids else m.group(0), text)
    return _EMPTY_CITE.sub("", text).strip()


def residual_markers(text: str) -> list[str]:
    """Citation-like markers still in a reader-facing answer (after `_CITE` stripped the canonical ones)."""
    return [m.group(0) for m in _RESIDUAL_MARKER.finditer(text)]


def _norm_num(n: str) -> str:
    n = re.sub(r"[,\u00a0\u202f\u2009 ]", "", n)
    if "." in n:
        n = n.rstrip("0").rstrip(".")
    return n


def evidence_numbers(text: str) -> set[str]:
    """Normalised numbers in evidence text. A thousands gap counts both ways: "1 853" gives 1853, and
    also 1 and 853 in case the space separated two numbers (a merged table cell "100 256")."""
    return {_norm_num(t) for t in numeric_tokens(text) + numeric_tokens(join_digit_groups(text))}


def _decimal(n: str) -> Optional[Decimal]:
    try:
        return abs(Decimal(n))
    except ArithmeticError:        # "1.2.3" (a version or section number the number pattern also reads)
        return None


def _places(n: str) -> int:
    return len(n.partition(".")[2])


def _is_rounded_form(n: str, evidence: Iterable[str]) -> bool:
    """`n` is an evidence number with fewer decimals, rounded or cut: "0.5133" for a chart's
    "0.5133333333333333". It needs a decimal point and two significant digits ("0.5" could be a
    rounding of anything from 0.45 to 0.59)."""
    places, value = _places(n), _decimal(n)
    if not places or value is None or len(n.replace(".", "").lstrip("0")) < 2:
        return False
    step = Decimal(1).scaleb(-places)
    for e in evidence:
        full = _decimal(e) if _places(e) > places else None
        if full is not None and value in (full.quantize(step, "ROUND_HALF_UP"), full.quantize(step, "ROUND_DOWN")):
            return True
    return False


def _is_difference(n: str, stated: Iterable[str]) -> bool:
    """`n` is the gap between two of the `stated` numbers, both on one scale (two fractions or two
    values of at least 1): "0.003" beside 0.888 and 0.885. Arithmetic on the page, so it needs no
    evidence of its own."""
    value = _decimal(n)
    values = [v for v in map(_decimal, dict.fromkeys(stated)) if v is not None]
    return bool(value) and any(abs(a - b) == value and (a < 1) == (b < 1)
                               for i, a in enumerate(values) for b in values[i + 1:])


def unsupported_numbers(answer: str, evidence: str) -> list[str]:
    """Numbers in the answer that do not occur in the evidence (small integers ignored). Groups split by a
    plain space ("1 853") are supported together when the evidence has the joined number. A rounded form
    of an evidence number (`_is_rounded_form`) is supported, and so is the difference of two supported
    numbers stated in the same sentence or the one before it (`_is_difference`). The operands must be
    that close: across a whole answer some pair of unrelated values often differs by a third (Attention,
    FYP-8: "2.3 × 10¹⁹ FLOPs" beside BLEU 26 and 23.7 elsewhere).
    Both sides are compared as magnitudes. The answer's numbers are read without a sign (`_ANSWER_NUM`), while
    the evidence keeps one (`evidence_numbers`, also on a range's second end: "30%-74%" gives -74). Matched
    signed, a number copied from "(-3.8 pp, 95% CI [-7.6, -0.5])" could never be supported: Freehand's
    inventory rejected 33 correct facts so (of 44 rejected), among them the significance of the Codex
    prompt+tools ablation and the "-93% to -98%" static-prefix cut. A sign error is not caught either way."""
    ev = {n.lstrip("-") for n in evidence_numbers(evidence)}
    text = _CITE.sub("", answer)
    joined = [m.span() for m in _GROUPED_NUM.finditer(text) if " " in m.group(0) and _norm_num(m.group(0)) in ev]
    breaks = [m.start() for m in re.finditer(_SPLIT_SENTENCES, text)]
    stated: dict[int, list[str]] = defaultdict(list)       # sentence number → its supported numbers
    flagged: dict[str, list[int]] = {}                     # number → the sentences it is in
    for m in _ANSWER_NUM.finditer(text):
        n = _norm_num(m.group(0))
        if "." not in n and n.isdigit() and int(n) <= 12:
            continue
        if any(a <= m.start() < b for a, b in joined):
            continue
        sentence = sum(pos < m.start() for pos in breaks)
        if n in ev or _is_rounded_form(n, ev):
            stated[sentence].append(n)
        else:
            flagged.setdefault(n, []).append(sentence)
    return [n for n, where in flagged.items()
            if not all(_is_difference(n, stated[i] + stated[i - 1]) for i in where)]


# ─────────────────────────────────────────────
# ROW CHECK — is each number attached to the right table row / column?
# ─────────────────────────────────────────────
# The number check above only asks whether a number occurs in the evidence. The
# dominant remaining error is a real number attached to the wrong row: DeepSeek-OCR's
# summary gave 0.138 (Large / Gundam rows) as the 100-token result, and a Springer
# paper's F3 numbers were reported as TGS. Table chunks list one row per line
# ("label — column: value; …", doc_utils.linearize_row), so every number can be traced
# to its cells deterministically; a cheap second model then judges whether each
# sentence attributes the number to one of those cells, and mismatches are repaired.
ROWCHECK_MAX_CELLS = 4
_EV_BLOCK = re.compile(r"^\[([EG]\d+)\]", re.M)


@dataclass
class Cell:
    eid: str
    table: str          # "Table 3", or "graph" for a [G#] fact
    row: str
    column: str
    value: str
    line: str           # the whole row / fact, for context


def evidence_cells(evidence: str) -> list[Cell]:
    """Every (table, row, column, value) cell in the evidence's table chunks, plus graph facts: a score
    fact is one cell, a comparison line one cell per row (FYP-132), its row the model with its identity
    ("DeepSeek-OCR [Tokens=1853; Mode=Gundam-M †200dpi]"), its column the metric, dataset and condition."""
    cells: list[Cell] = []
    for g in comparison_groups(evidence):
        column = f"{g.metric}" + (f" on {g.dataset}" if g.dataset else "") + (f" [{g.condition}]" if g.condition else "")
        for r in g.rows:
            label = row_label(r)
            cells.append(Cell(r["eid"], "graph", label, column, r["value"],
                              f"comparison line {r['eid']}: {label} — {column}: {r['value']}"))
    starts = [m.start() for m in _EV_BLOCK.finditer(evidence)] + [len(evidence)]
    for a, b in zip(starts, starts[1:]):
        block = evidence[a:b].strip()
        eid = _EV_BLOCK.match(block).group(1)
        if eid.startswith("G"):
            # "[G3] DeepSeek-OCR — edit distance on OmniDocBench [Book; Small]: 0.085 (p.12)"
            m = re.match(r"\[G\d+\]\s*(.+?) — (.+):\s*(\S[^:]*?)(?: \(p\.[\d, ]+\))?$", block)
            if m:
                cells.append(Cell(eid, "graph", m.group(1), m.group(2), m.group(3), block[len(eid) + 2:].strip()))
            continue
        lines = block.splitlines()
        if not lines or not re.match(r"\[E\d+\] table\b", lines[0]):
            continue
        tm = re.search(r"\)\s*(Table\s+[A-Za-z]?\d+[a-z]?)", lines[0])
        table = tm.group(1) if tm else "table"
        for ln in lines[1:]:
            if " — " not in ln or ln.startswith("Columns:"):
                continue
            label, rest = ln.split(" — ", 1)
            for part in rest.split("; "):
                if ": " in part:
                    col, val = part.rsplit(": ", 1)
                    cells.append(Cell(eid, table, label.strip(), col.strip(), val.strip(), ln.strip()))
    return cells


_SPACED_DECIMAL = re.compile(r"(?<=\d)\s\.\s(?=\d)")    # PDF text layer: "28 . 4" (also U+202F)
_CLAUSE_SPLIT = re.compile(r",|;|\band\b|\bwhile\b|\bwhereas\b|\bcompared\b|\bversus\b|\bvs\.?")


def _sentence_numbers(text: str) -> list[str]:
    out = []
    for m in _ANSWER_NUM.finditer(text):
        n = _norm_num(m.group(0))
        if "." not in n and n.isdigit() and (int(n) <= 12 or 1900 <= int(n) <= 2100):
            continue
        out.append(n)
    return out


_DASHES = str.maketrans({c: "-" for c in "\u2010\u2011\u2012\u2013\u2014\u2212"} |
                        {c: " " for c in "\u00a0\u202f\u2009"})


_CONTRAST_WORDS = re.compile(r"\b(?:instead of|rather than|than|vs\.?|versus|compared|from|to|or)\b", re.I)


def _contrasted(clause: str, a: str, b: str) -> bool:
    """Are the two numbers joined as a range/contrast ("64 to 400", "100 instead of 256", "n × 100 + 256")?"""
    pos = {}
    for m in _ANSWER_NUM.finditer(clause):
        pos.setdefault(_norm_num(m.group(0)), (m.start(), m.end()))
    if a not in pos or b not in pos:
        return False
    (s1, e1), (s2, e2) = sorted([pos[a], pos[b]])
    between = clause[e1:s2]
    if len(between.strip()) <= 3 and re.search(r"[-\u2013\u2014+×x/]", between):
        return True
    return bool(_CONTRAST_WORDS.search(between))


def _names_row(clause: str, labels: set[str]) -> bool:
    """Does the clause name one of these table rows? ("Large (group: X)" → "large")"""
    low = clause.translate(_DASHES).lower()
    for label in labels:
        bare = re.sub(r"\s*\(group:[^)]*\)", "", label.translate(_DASHES)).lower()
        bare = re.sub(r"\s*\[\d+\]", "", bare).strip()
        if bare and bare in low:
            return True
        toks = [t for t in re.findall(r"[a-z][a-z0-9.\-]+", bare) if len(t) >= 3]
        if toks and all(re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", low) for t in toks):
            return True
    return False


def prose_numbers(evidence: str) -> set[str]:
    """Numbers printed in the evidence's prose (text and figure blocks, not tables or graph facts)."""
    out: set[str] = set()
    starts = [m.start() for m in _EV_BLOCK.finditer(evidence)] + [len(evidence)]
    for a, b in zip(starts, starts[1:]):
        block = evidence[a:b]
        if block.startswith("[G") or re.match(r"\[E\d+\] table\b", block):
            continue
        body = block[block.find("]") + 1:]                         # not the "[E12]" label
        out |= evidence_numbers(_SPACED_DECIMAL.sub(".", body))
    return out


def number_provenance(answer: str, evidence: str) -> list[dict]:
    """
    [{sentence, numbers: {n: [cell descriptions]}, conflicts: [hint]}] for sentences whose
    numbers occur in table cells. A conflict is two numbers stated in the same clause
    ("using only 100 vision tokens yields 0.138") that come from different rows of one table.
    """
    cells = evidence_cells(evidence)
    by_num: dict[str, list[Cell]] = defaultdict(list)
    for c in cells:
        for n in evidence_numbers(_SPACED_DECIMAL.sub(".", c.value)):
            by_num[n].append(c)

    def rows(n: str) -> dict[str, set[str]]:
        out: dict[str, set[str]] = defaultdict(set)
        for c in by_num.get(n, []):
            if c.table != "graph":
                out[c.table].add(c.row)
        return out

    result = []
    for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", _SPACED_DECIMAL.sub(".", answer)):
        plain = _CITE.sub("", sent).strip()
        nums: dict[str, list[str]] = {}
        for n in _sentence_numbers(plain):
            if n in nums or n not in by_num:
                continue
            nums[n] = [f"graph fact: {c.line[:220]}" if c.table == "graph" else
                       f"{c.table}, row \"{c.row}\", column \"{c.column}\" (full row: {c.line[:260]})"
                       for c in by_num[n][:ROWCHECK_MAX_CELLS]]
        if not nums:
            continue
        conflicts, definite = [], []
        for clause in _CLAUSE_SPLIT.split(plain):
            traced = [n for n in dict.fromkeys(_sentence_numbers(clause)) if n in nums]
            for i, a in enumerate(traced):
                for b in traced[i + 1:]:
                    ra, rb = rows(a), rows(b)
                    for table in set(ra) & set(rb):
                        if ra[table] & rb[table]:
                            continue
                        msg = (f"{a} (row {', '.join(sorted(ra[table]))[:80]}) and {b} "
                               f"(row {', '.join(sorted(rb[table]))[:80]}) are stated together but "
                               f"come from different rows of {table}")
                        conflicts.append(msg)
                        # "using 100 vision tokens yields 0.138" names neither row: the two
                        # values are fused into one setting. A comparison names at least one
                        # ("surpasses GOT-OCR2.0 (256 tokens) using only 100 vision tokens") and
                        # is left to the LLM check.
                        if not (_names_row(clause, ra[table]) or _names_row(clause, rb[table])
                                or _contrasted(clause, a, b)):
                            definite.append({"sentence": plain, "number": b, "correct": msg})
        result.append({"sentence": plain, "numbers": nums, "conflicts": conflicts, "definite": definite})
    return result


def _rows_named(rows: Sequence[dict], text: str) -> list[dict]:
    """The rows of one experiment a text names, model by model: the rows of the modes it names (as written,
    case-sensitively and as a whole name: "Large" names a mode, "a large margin" does not; "Gundam" is not
    "Gundam-M"), else every row of a model it names. Dashes are normalised first (gpt-oss writes "Gundam-M" with U+2011)."""
    flat = text.translate(_DASHES)
    out: list[dict] = []
    for model in dict.fromkeys(r["model"] for r in rows):
        mine = [r for r in rows if r["model"] == model]
        modes = [r for r in mine if (m := mode_name(r).translate(_DASHES))
                 and re.search(rf"(?<![\w-]){re.escape(m)}(?![\w-])", flat)]
        out += modes or (mine if name_spans(flat, base_name(model)) else [])
    return out


def comparison_owner_mismatches(answer: str, evidence: str) -> list[dict]:
    """Deterministic (FYP-132): a value of a `[G#]` comparison line given to the wrong row of its own model
    ("attains 0.157 … in Base mode" where the line gives 0.157 to Gundam-M). A value is judged in the clause
    it sits in: the clause names a row of the model that owns the value (its mode), and no row the whole
    sentence names owns it. A contrast that names the owner too ("Gundam-M's 0.123 beats Base") and a value
    of a model the clause does not name ("the strongest baseline, at 0.287") are left alone.
    `[{sentence, number, correct}]`, the sentence as `number_provenance` writes it."""
    groups = comparison_groups(evidence)
    if not groups:
        return []
    out: list[dict] = []
    for sent in re.split(_SPLIT_SENTENCES, _SPACED_DECIMAL.sub(".", answer)):
        plain = _CITE.sub("", sent).strip()
        seen: set[str] = set()
        for clause in _CLAUSE_SPLIT.split(plain):
            for n in _sentence_numbers(clause):
                if n in seen:
                    continue
                try:
                    v = float(n)
                except ValueError:
                    continue
                holders = [g for g in groups if g.rows_valued(v)]
                owners = [r for g in holders for r in g.rows_valued(v)]
                if not owners:
                    continue
                in_sentence = [r for g in holders for r in _rows_named(g.rows, plain)]
                if any(r is o for r in in_sentence for o in owners):
                    continue
                models = {o["model"] for o in owners}
                wrong = [r for g in holders for r in _rows_named(g.rows, clause)
                         if r["model"] in models and not any(r is o for o in owners)]
                if not wrong:
                    continue
                seen.add(n)
                where = "; ".join(dict.fromkeys(
                    f"{row_label(o)} on {g.metric}" + (f" on {g.dataset}" if g.dataset else "")
                    + (f" [{g.condition}]" if g.condition else "") + f" ({o['eid']})"
                    for g in holders for o in g.rows_valued(v)))
                named = ", ".join(dict.fromkeys(row_label(r) for r in wrong))
                out.append({"sentence": plain, "number": n,
                            "correct": f"{n} belongs to {where}, not to {named}"})
    return out


class RowVerdict(BaseModel):
    id: int
    number: str
    verdict: Literal["MATCH", "MISMATCH", "UNCLEAR"]
    correct: str


class RowVerdicts(BaseModel):
    verdicts: list[RowVerdict]


ROWCHECK_SYSTEM = ("You check that numbers in a summary of a research paper are attributed to the right "
                   "table cell. You are strict about rows (model, variant, mode, token budget, dataset, "
                   "setting) and columns (metric, split, language), and lenient about wording.")

ROWCHECK_PROMPT = """Each numbered sentence below comes from a summary. Under it, every number it contains is
listed with the table cells (or graph facts) of the paper where that number appears.

For each number, answer:
- MATCH if the sentence attaches the number to the same row (model/variant/setting/dataset) and the same
  column (metric/split) as at least one of its listed cells;
- MISMATCH if the sentence attaches it to a different row or metric than every listed cell
  (e.g. calls a "Large" row's value the "100-token" result, or a recall value a precision);
- UNCLEAR if the sentence does not say enough to tell.
A NOTE under a sentence means two of its numbers are stated together in one clause but come from
different rows. If the sentence presents them as belonging to the same model/setting (e.g. "using only
100 vision tokens yields 0.138", where 100 is the Small row and 0.138 the Large row), the result value
is a MISMATCH. If the sentence clearly contrasts two different models/rows, it is fine.
For MISMATCH, "correct" states what the number really is, from the cells (e.g. "0.138 is the English
overall edit distance of the Large (400 tokens) mode"); otherwise "".

{items}"""


# "400 tokens (285 valid tokens)", "100 vision tokens (640 × 640 resolution)": a number in parentheses
# qualifies the number just before it. FYP-8 found "with only 100 tokens (≈ 285 valid tokens)" certified
# because both numbers sit somewhere in the evidence prose; the paper pairs 285 with 400 (FYP-38).
_PAREN_NUM = r"\d[\d,]*(?:\.\d+)?"
_PAREN_PAIR = re.compile(
    rf"(?<![\w.\-\u2010\u2011])({_PAREN_NUM})(?![\w.])\s*(?:[A-Za-z][\w-]*\s*){{0,3}}\(\s*(?:≈|~|approx\.?|approximately|about|roughly)?\s*({_PAREN_NUM})(?![\d.])"
)


def _paren_pairs(text: str) -> list[tuple[str, str, str]]:
    """(outer number, number in parentheses, matched text) for "A unit (B …)" patterns."""
    return [(_norm_num(m.group(1)), _norm_num(m.group(2)), m.group(0)) for m in _PAREN_PAIR.finditer(text)]


def paren_pair_mismatches(answer: str, evidence: str) -> list[dict]:
    """Deterministic: the answer puts a parenthesised number next to a different number than the evidence
    does ("100 tokens (285 valid)" where the evidence has "400 tokens (285 valid)"). Only numbers the
    evidence itself parenthesises after another number are judged; small integers (≤ 12) are skipped."""
    owners: dict[str, set[str]] = {}
    for outer, inner, _ in _paren_pairs(evidence):
        owners.setdefault(inner, set()).add(outer)
    out: list[dict] = []
    for sent in re.split(_SPLIT_SENTENCES, answer):
        for outer, inner, text in _paren_pairs(sent):
            if inner not in owners or outer in owners[inner] or (inner.isdigit() and int(inner) <= 12):
                continue
            right = ", ".join(sorted(owners[inner]))
            out.append({"sentence": sent.strip(), "number": inner,
                        "correct": f"in the evidence {inner} qualifies {right}, not {outer} (\"{text.strip()}\")"})
    return out


# ─────────────────────────────────────────────
# COMPARISON CHECK — do the comparison words agree with the numbers? (FYP-101)
# ─────────────────────────────────────────────
# gpt-oss ignores the contract's "never call two different values comparable" and wrote "0.842 … while
# remaining below the human score (0.738)". Deterministic: a clause's subject value (the nearest value
# before its comparison word, or the first after "reaches / achieves / scores …" or a connective such as
# "while") against each value that follows a comparison word.
# "below / above / higher than …" are checked on the numbers alone; "outperforms / trails …" only when
# the metric's direction is known (from the sentence, or the evidence's "(lower is better)" / ↑ / ↓);
# "comparable to / on par with …" must join equal values. Not values: counts with a unit ("795 tokens",
# "10×", "62 K"), numbers glued to a name ("GPT4.1", "Qwen2.5-VL-72B") and mantissas ("2.3 × 10¹⁹").
# A number joined to another by "/" is a fraction or a pair ("1/4 the training cost", "30.1/45.2"), not a compared
# value: which side the comparison is about cannot be read.
_CMP_NUM = re.compile(r"(?<![\w.\-])(?<!\d/)(\d+(?:,\d{3})*(?:\.\d+)?)(\s?%)?(?!\w|\.\w|-\w|/\d)")
_CMP_NOT_A_VALUE = re.compile(
    r"\s*(?:[×x·]\s*10|[KMBkmb]\b|×|x\b|tokens?\b|pages?\b|layers?\b|heads?\b|param\w*|GPUs?\b|nodes?\b|"
    r"epochs?\b|steps?\b|images?\b|samples?\b|languages?\b|days?\b|hours?\b|minutes?\b|seconds?\b|ms\b|s\b|"
    r"fps\b|dpi\b|px\b|[KMGT]i?B\b|bytes?\b|times\b|-?fold\b|words?\b|characters?\b|documents?\b|files?\b|"
    r"frames?\b|videos?\b|slides?\b|iterations?\b|dimensions?\b|channels?\b)", re.I)
_CMP_WORDS = (
    # (pattern, relation of subject to object): lt / gt on the values, better / worse by the metric's
    # direction, eq for "about the same".
    (r"below|(?:lower|less|smaller)(?:\s*\((?:better|worse)\))?\s+than|under(?=\s+\(?\d)", "lt"),
    (r"above|(?:higher|greater|larger|more)(?:\s*\((?:better|worse)\))?\s+than|exceed(?:s|ing|ed)?", "gt"),
    (r"out-?perform(?:s|ing|ed)?|beat(?:s|ing)?|surpass(?:es|ing|ed)?|better\s+than|superior\s+to|"
     r"improv(?:es|ing|ed)\s+(?:on|upon|over)|ahead\s+of", "better"),
    (r"trail(?:s|ing|ed)?|behind|worse\s+than|inferior\s+to|under-?perform(?:s|ing|ed)?|falls?\s+short\s+of", "worse"),
    (r"comparable\s+(?:to|with)|on\s+par\s+with|close\s+to|similar\s+to|in\s+line\s+with|match(?:es|ing)", "eq"),
)
_CMP_RE = re.compile(r"(?<![\w-])(?:" + "|".join(f"(?P<r{i}>{p})" for i, (p, _) in enumerate(_CMP_WORDS))
                     + r")(?![\w-])", re.I)
_CMP_NEGATED = re.compile(r"\b(?:not|no|never|n't)\s+(?:\w+\s+)?$", re.I)
_CMP_NEW_SUBJECT = re.compile(r"\b(?:reach(?:es|ed|ing)?|achiev(?:es|ed|ing)|attain(?:s|ed|ing)?|scor(?:es|ed|ing)|"
                              r"record(?:s|ed|ing)?|obtain(?:s|ed|ing)?|gets?|getting|yield(?:s|ed|ing)?)\b", re.I)
# After one of these, a value that comes before the next comparison word becomes the subject
# ("…, while the Base (0.137) and Large (0.138) variants … beat dots.ocr (0.182)"); a comparison word
# that comes first keeps the old subject ("attains 0.842, … while remaining below the human (0.738)").
_CMP_CONNECTIVE = re.compile(r"\b(?:while|whilst|whereas|but|although|though)\b|,\s*and\b", re.I)
_DIRECTION_IN_EVIDENCE = re.compile(r"([A-Za-z][\w .'/-]{1,40}?)\s*(?:\((higher|lower) is better\)|\(?\s*([↑↓]))")


def metric_directions(evidence: str) -> dict[str, str]:
    """{metric name (lower case): "higher" | "lower"} wherever the evidence states a direction: graph
    facts' "(lower is better)", table headers' ↑ / ↓. The first statement of a name wins."""
    out: dict[str, str] = {}
    for m in _DIRECTION_IN_EVIDENCE.finditer(evidence):
        name = re.sub(r"^.*(?:—|:|\||\[|\()\s*", "", m.group(1)).strip(" .-").lower()
        if len(name) >= 2:
            out.setdefault(name, (m.group(2) or ("higher" if m.group(3) == "↑" else "lower")).lower())
    return out


def _sentence_direction(sentence: str, directions: dict[str, str]) -> Optional[str]:
    low = sentence.lower().replace("-", " ")   # "edit-distance" names the metric "edit distance"
    m = re.search(r"\b(higher|lower|larger|smaller)\s+is\s+better", low)
    if m:
        return "higher" if m.group(1) in ("higher", "larger") else "lower"
    if re.search(r"\blower\s*\(better\)|\bhigher\s*\(worse\)", low):
        return "lower"
    if re.search(r"\bhigher\s*\(better\)|\blower\s*\(worse\)", low):
        return "higher"
    found = {d for name, d in directions.items()
             if re.search(rf"(?<!\w){re.escape(name.replace('-', ' '))}(?!\w)", low)}
    return found.pop() if len(found) == 1 else None


# FYP-129: a comparison is bound to the result rows of one experiment (comparison_facts.comparison_groups:
# the [G#] comparison lines, grouped by results_core.align_rows), which also give the metric's direction.
# "also lower than the baselines" / "better than those baselines" compare with every other row, or with the
# rows the sentence named before, when that is clear. Each claim is verified (bound to one experiment and
# true), contradicted (the numbers say otherwise) or unresolved (unknown direction, conflicting values,
# ambiguous experiment or targets, values from different experiments or not in the result rows).
_PLURAL_TARGET = re.compile(
    r"\s+(?:(?P<all>all(?:\s+of)?(?:\s+the)?(?:\s+other)?|every(?:\s+other)?|each(?:\s+other)?)"
    r"|(?P<ref>both(?:\s+of)?(?:\s+the)?|the(?:\s+other)?|those|these))"
    r"(?:\s+[\w.\-]+){0,2}?\s+(?:baselines?|competitors?|models|methods|systems|pipelines|approaches|alternatives|rivals|"
    r"rows|entries)\b"
    r"|\s+(?P<them>them)\b", re.I)
# "all baselines" are the other systems; "all competitors / every other system / all rows" also take in the main
# system's own other rows (its other modes): "Base (0.474) is worse than all competitors" while Small is 0.530.
_BASELINE_NOUN = re.compile(r"\b(?:baselines?|pipelines?)\b", re.I)
# Two subject values listed before one comparison word ("the Base (0.240) and Large (0.208) settings are lower
# than …"): the gap between them, and the plural verb that makes the comparison theirs (FYP-132).
_SUBJECT_JOIN = re.compile(r"[\s)\]]*(?:,\s*(?:and\s+)?|\s+and\s+|\s*&\s*)(?:the\s+)?"
                           r"(?:[A-Z][\w.†-]*(?:\s+[\w.†-]+){0,2}\s*)?[(\[]?\s*")
_PLURAL_VERB = re.compile(r"\b(?:are|were|both)\b", re.I)
_SINGULAR_VERB = re.compile(r"\b(?:is|was|has)\b", re.I)
# Superlatives (FYP-132): "records 0.157, the best among all rows", "attains the lowest score of 0.123". The value
# is the one right before the word (only a comma / "is" between) or right after it ("… of / at 0.123"); it must be
# the extreme of every row of its experiment, the main system's other modes included. A scoped superlative ("the
# best among the end-to-end models", "second best") is not judged, nor is a negated one ("does not have the lowest
# …", "0.181, not the best"): the negation would be lost if the word were removed.
_SUPERLATIVE = re.compile(r"(?<![\w-])(?:the\s+)?(best|worst|lowest|highest)(?![\w-])", re.I)
_SUP_BEFORE = re.compile(r"[\s)\]]*(?:,\s*)?(?:(?:which\s+)?(?:is|was|remains|being)\s+)?", re.I)
_SUP_AFTER = re.compile(r"[^,;:()\d]{0,60}?\b(?:of|at|with|is|was)\s+(?:only\s+|just\s+)?|\s*\(?\s*", re.I)
_SUP_ORDINAL = re.compile(r"(?:second|third|fourth|next|near(?:ly)?|almost)[\s-]*(?:the\s+)?$", re.I)
# "among all rows / every system / all of the other models" is global, "among all end-to-end models / all models
# under 1B parameters / all models at the same parameter budget" is not: only a bare row noun may follow "all", and
# only a value, the experiment's own dataset ("on English overall") or the next clause may follow that. Anything
# else restricts the rows, so the superlative is scoped (unresolved).
_SUP_GLOBAL = re.compile(
    r"\s+(?:(?:among|of|across)\s+(?:all|every)(?:\s+of)?(?:\s+the)?(?:\s+(?:other|listed|compared|reported|"
    r"evaluated|tested|remaining))?(?:\s+(?:rows?|entries|entry|systems?|models?|methods?|baselines?|competitors?|"
    r"approaches|approach|pipelines?|alternatives|results|configurations?|settings?|modes?|variants?|others))?"
    r"|overall)(?![\w-])", re.I)
_SUP_FOLLOW = re.compile(
    r"\s*(?:$|[,.;:()\[\]]|(?:while|whilst|whereas|so|thus|is|was)\b|"
    r"(?:at|with)\s+(?:only\s+|just\s+)?\d|with\s+(?:an?\s+|the\s+|its\s+)?(?:[\w-]+\s+){0,3}?(?:of|at)\s+\d|"
    r"by\s+(?:a\s+(?:wide|large|clear|small|narrow)\s+margin\b|\d)|across\s+(?:all|every|both)\b|"
    r"in\s+(?:the\s+|this\s+)?(?:table|paper|comparison|benchmark|evaluation|experiment)\b|"
    r"on\s+(?P<on>[^,;:()\[\]]+?)(?=\s*(?:$|[,;:()\[\]]|\.(?!\d)|\s(?:while|whilst|whereas|but|so|thus|with|at)\b)))",
    re.I)
# What may follow "on" (besides the words of the experiment's metric, dataset and condition): "on this benchmark".
_SUP_ON_WORDS = frozenset({"the", "this", "that", "same", "its", "both", "and", "benchmark", "benchmarks", "dataset",
                           "datasets", "split", "subset", "set", "test", "task", "overall"})
# A restriction right after the word (after "overall", or after the value of "the lowest … of 0.123"):
# "on a single GPU", "at the same budget", "under 1B parameters"; checked by _SUP_FOLLOW.
_SUP_RESTRICT = re.compile(r"\s+(?:on|at|under|below|above|using|with(?:out)?\s+(?:fewer|more|less|under|over|"
                           r"at\s+most|at\s+least|similar|comparable))\b", re.I)
_SUP_SCOPE = re.compile(r"\s+(?:overall\s+)?(?:among|of|in|for|within|across)\s+(?:the\s+|its\s+|their\s+)?\w", re.I)
# "its best", "DeepSeek-OCR's lowest": the best of one system's own rows, not of every row.
_SUP_POSSESSIVE = re.compile(r"(?:\b(?:its|their|our|his|her)|\w['’]s)\s+$", re.I)
# A negation before the word, since the last clause-starting contrast ("does not have the lowest …"; "isn't the
# best"), or between the word and its value. A contrast closed by a comma before the word is parenthetical ("does
# not, though, have …", "although X, it has …"), and "not yet" is still a negation: neither starts a clause.
_SUP_NEGATED = re.compile(r"\b(?:not|never|no|none|nor|neither|cannot|fail(?:s|ed)?\s+to)\b|n['’]t\b", re.I)
_SUP_CONTRAST = re.compile(r"(?<!\bnot\s)(?<!\bnever\s)(?<!n['’]t\s)\b(?:but|yet|while|whilst|whereas|although|though)\b",
                           re.I)


def _sup_follow_ok(clause: str, pos: int, groups: Sequence[Group]) -> bool:
    """Does what follows `pos` leave the superlative's rows unrestricted (see _SUP_FOLLOW)?"""
    f = _SUP_FOLLOW.match(clause, pos)
    if not f or f.group("on") is None:
        return bool(f)
    names = {w for g in groups for w in re.findall(r"\w+", f"{g.metric} {g.dataset} {g.condition}".lower())}
    return all(w in names or w in _SUP_ON_WORDS for w in re.findall(r"\w+", f.group("on").lower()))


# A count right after the comparison word is its object ("the ratio is below 10×"): no value follows.
_CMP_FILLER = re.compile(r"\s*(?:(?:a|an|the|about|around|roughly|approximately|nearly|almost|just|only|~|≈)\s*)*",
                         re.I)
# What stands before a comparison word and goes with it when the comparison is removed.
_CMP_LEAD = re.compile(
    r"(?:,\s*|\s+)(?:(?:which|that)\s+(?:is|are|was|were)\s+|(?:is|are|was|were)\s+|"
    r"(?:while|whilst|whereas|and|thus|so)\s+(?:(?:remaining|staying|being|is|are)\s+)?)?"
    r"(?:(?:also|still|even|thus|clearly|well|far|much|slightly|significantly|substantially|markedly|"
    r"considerably|notably|comfortably|again|thereby)\s+)*$", re.I)
_WHY = {"lt": "is not lower than", "gt": "is not higher than", "eq": "differs from"}


def _directions(evidence: str, groups: Sequence[Group]) -> dict[str, str]:
    out = metric_directions(evidence)
    for g in groups:
        if g.direction and len(g.metric) >= 2:
            out.setdefault(g.metric.lower(), g.direction)
    return out


def _holds(rel: str, a: float, b: float) -> bool:
    return {"lt": a < b and not same(a, b), "gt": a > b and not same(a, b), "eq": same(a, b)}[rel]


def _sentence_claims(plain: str, groups: Sequence[Group], directions: dict[str, str]) -> list[dict]:
    """Every comparison in one sentence (citations already dropped), each with its `verdict`. `word_span`,
    `lead` and `end` are offsets into `plain`, for `remove_contradicted`."""
    text = plain.replace(UNVERIFIED_MARK.strip(), " " * len(UNVERIFIED_MARK.strip()))
    # "1\u202f853" is one value; as "1,853", so offsets into `text` still slice `plain`
    text = join_digit_groups(text, plain=False, sep=",").translate(_DASHES)
    sentence_direction: list[Optional[str]] = []      # computed once, when first needed
    claims: list[dict] = []
    start = 0

    def direction_of(common: Sequence[Group]) -> Optional[str]:
        if common:
            dirs = {g.direction for g in common}
            return dirs.pop() if len(dirs) == 1 else None
        if not sentence_direction:
            sentence_direction.append(_sentence_direction(text, directions))
        return sentence_direction[0]

    def claim(cmp: tuple, subject: tuple, targets: str, end: int, verdict: str, reason: str, number: str,
              correct: str = "") -> dict:
        ws = start + cmp[0]
        lead = _CMP_LEAD.search(text, 0, ws)
        return {"sentence": plain, "word": cmp[4], "subject": subject[2], "targets": targets, "verdict": verdict,
                "reason": reason, "number": number, "correct": correct, "word_span": (ws, start + cmp[2]),
                "lead": lead.start() if lead else ws, "end": end}

    def subjects_of(subject: tuple, co: list[tuple], plural: bool) -> list[tuple]:
        """The values a comparison word is about: the subject, and the values listed with it when a plural
        verb joins them to the word ("… and Large (0.208) settings are lower than")."""
        return [*co, subject] if co and plural else [subject]

    for clause in text.split(";"):
        events: list[tuple] = []
        for m in _CMP_NUM.finditer(clause):
            kind = "skip" if not m.group(2) and _CMP_NOT_A_VALUE.match(clause, m.end()) else "num"
            events.append((m.start(), kind, m.end(), Decimal(m.group(1).replace(",", "")), bool(m.group(2))))
        for m in _CMP_RE.finditer(clause):
            rel = next(_CMP_WORDS[int(k[1:])][1] for k, v in m.groupdict().items() if v)
            events.append((m.start(), "cmp", m.end(), None if _CMP_NEGATED.search(clause[:m.start()]) else rel,
                           m.group(0)))
            p = _PLURAL_TARGET.match(clause, m.end())
            if p:
                events.append((p.start() + 1, "plural", p.end(), "all" if p.group("all") else "ref", p.group(0).strip()))
        for m in _CMP_CONNECTIVE.finditer(clause):
            events.append((m.start(), "and", m.end()))
        events.sort(key=lambda e: e[0])
        subject: Optional[tuple] = None             # (value, is_percent, text, start, end) in the clause
        co: list[tuple] = []                        # values listed with the subject ("Base (0.240) and Large (0.208)")
        plural, conn = False, 0                     # does the comparison word take them all; last connective's end
        cmp: Optional[tuple] = None
        last, opening, n_targets = 0, True, 0       # opening: a value now (re)sets the subject
        anchor = 0                                  # where the words naming the next subject may start
        for i, ev in enumerate(events):
            kind = ev[1]
            if kind == "cmp":
                # the verb since the subject (or the last connective) decides: "are lower than" takes every listed
                # value, "while only Large is lower than" the nearest; "yet lower than" keeps the reading
                if subject is not None:
                    seg = clause[max(subject[4], conn):ev[0]]
                    plural = False if _SINGULAR_VERB.search(seg) else True if _PLURAL_VERB.search(seg) else plural
                cmp, last, opening, n_targets, anchor = ev, ev[2], False, 0, ev[2]
                continue
            if kind == "and":
                opening, anchor, conn = True, ev[2], ev[2]
                continue
            if kind == "skip":
                if cmp is not None and not n_targets and _CMP_FILLER.fullmatch(clause, cmp[2], ev[0]):
                    cmp = None                      # "below 10×": the comparison was about the count
                continue
            if kind == "plural":
                nxt = next((e for e in events[i + 1:] if e[1] in ("num", "cmp", "and")), None)
                if subject is None or cmp is None or cmp[3] is None or n_targets or (nxt and nxt[1] == "num"):
                    continue                        # "the baselines (0.2 and 0.3)": the values are the targets
                n_targets += 1
                subjects = subjects_of(subject, co, plural)
                together = {float(x[0]) for x in subjects}    # a subject is not its own competitor
                for subj in subjects:
                    claims.append(_plural_claim(claim, cmp, subj, ev, start, text, groups, direction_of, together))
                continue
            s, _, e, value, pct = ev
            if opening or cmp is None or _CMP_NEW_SUBJECT.search(clause[last:s]):
                # the nearest value before the comparison word: "Tiny 0.386 and Small 0.221, with Small
                # beating …" compares 0.221
                joined = subject is not None and cmp is None and _SUBJECT_JOIN.fullmatch(clause, subject[4], s)
                co = [*co, subject] if joined and subject is not None else []
                plural, conn = False, 0
                subject = (value, pct, plain[start + s:start + e], s, e, clause[max(anchor, s - 60):s])
                cmp, last, opening = None, e, True
                continue
            if re.search(r"\bthan\b", clause[last:s]):
                cmp = None                          # "matching X and far cheaper than Y's 0.003": another comparative
                continue
            if re.search(r"\b(?:except|excluding|apart\s+from|other\s+than|save\s+for)\b", clause[last:s], re.I):
                continue                            # "better than all except dots.ocr (0.16)": not a target
            if subject is None or cmp[3] is None or subject[1] != pct:
                continue
            target = (value, s, e, clause[last:s])
            last, n_targets = e, n_targets + 1
            for subj in subjects_of(subject, co, plural):
                if subj[1] == pct:
                    claims.append(_pair_claim(claim, cmp, subj, target, start, text, groups, direction_of))
        claims += _superlative_claims(clause, events, start, plain, text, groups, claim)
        start += len(clause) + 1
    return claims


def _superlative_claims(clause: str, events: list[tuple], start: int, plain: str, text: str,
                        groups: Sequence[Group], claim: Callable) -> list[dict]:
    """The clause's superlatives ("the best", "lowest", …) with their verdicts (see _SUPERLATIVE)."""
    out: list[dict] = []
    nums = [e for e in events if e[1] == "num"]
    for m in _SUPERLATIVE.finditer(clause):
        if _SUP_ORDINAL.search(clause, 0, m.start()):
            continue
        word = m.group(1).lower()
        after = next((e for e in nums if e[0] >= m.end()), None)
        before = next((e for e in reversed(nums) if e[2] <= m.start()), None)
        if after is not None and _SUP_AFTER.fullmatch(clause, m.end(), after[0]):
            ev, removable = after, True
        elif before is not None and _SUP_BEFORE.fullmatch(clause, before[2], m.start()):
            ev, removable = before, bool(re.match(r"[\s)\]]*,", clause[before[2]:m.start()]))
        else:
            continue
        g_end = m.end()
        scope = _SUP_GLOBAL.match(clause, m.end())
        if scope and _sup_follow_ok(clause, scope.end(), groups):
            g_end, scoped = scope.end(), False
        else:
            # "among all end-to-end models", "the best overall on a single GPU", "of 0.123 at the same budget"
            rest = [scope.end() if scope else m.end()] + ([ev[2]] if ev is after else [])
            scoped = ((bool(scope) and scope.group(0).strip().lower() != "overall")
                      or bool(_SUP_SCOPE.match(clause, m.end()) or _SUP_POSSESSIVE.search(clause, 0, m.start()))
                      or any(_SUP_RESTRICT.match(clause, p) and not _sup_follow_ok(clause, p, groups) for p in rest))
        subject = (ev[3], ev[4], plain[start + ev[0]:start + ev[2]], ev[0], ev[2], clause[max(0, ev[0] - 60):ev[0]])
        sup = (m.start(), "sup", g_end, None, m.group(0))
        number = _norm_num(subject[2].rstrip("% "))
        end = start + g_end

        def verdict(v: str, reason: str = "", correct: str = "", sup=sup, subject=subject, end=end, number=number,
                    removable=removable) -> dict:
            c = claim(sup, subject, "every row", end, v, reason, number, correct)
            c.update(kind="superlative", removable=removable)
            return c

        since = max((c.end() for c in _SUP_CONTRAST.finditer(clause, 0, m.start())
                     if "," not in clause[c.end():m.start()]), default=0)
        if _SUP_NEGATED.search(clause, since, m.start()) or (ev is after and _SUP_NEGATED.search(clause, m.end(), ev[0])):
            out.append(verdict("unresolved", "negated superlative"))
            continue
        if scoped:
            out.append(verdict("unresolved", "scoped superlative"))
            continue
        value = float(subject[0])
        held = [g for g in groups if g.rows_valued(value)]
        cands = pick_groups(held, text, groups) if held else []
        if len(cands) != 1:
            out.append(verdict("unresolved", "not in the result rows" if not held else "ambiguous experiment"))
            continue
        g = cands[0]
        rows = [r for r in g.rows if r["number"] is not None]
        if any(g.conflicted(r) for r in rows):
            out.append(verdict("unresolved", "conflicting values"))
            continue
        if word in ("best", "worst"):
            if g.direction is None:
                out.append(verdict("unresolved", "direction unknown"))
                continue
            low = (word == "best") == (g.direction == "lower")
        else:
            low = word == "lowest"
        top = min(rows, key=lambda r: r["number"]) if low else max(rows, key=lambda r: r["number"])
        if same(top["number"], value):
            out.append(verdict("verified"))
        else:
            note = f" ({g.direction} is better)" if word in ("best", "worst") else ""
            out.append(verdict("contradicted", "", f"\"{m.group(0)}\" contradicts the numbers: {subject[2]} is not the "
                                                   f"{word} of {g.metric}" + (f" on {g.dataset}" if g.dataset else "")
                                                   + (f" [{g.condition}]" if g.condition else "")
                                                   + f"; {row_label(top)} has {top['value']}{note}"))
    return out


def _not_owner(g: Group, value: float, window: str) -> bool:
    """Does the text just before a value name a row of `g` (its mode first) that does not hold the value?"""
    named = named_rows(g.rows, window)
    return bool(named) and not any(r["number"] is not None and same(r["number"], value) for r in named)


def _pair_claim(claim, cmp, subject, target, start, text, groups, direction_of) -> dict:
    """Subject value against one printed value."""
    value, s, e, t_window = target
    number = text[start + s:start + e]
    sv, tv = float(subject[0]), float(value)
    held = [g for g in groups if g.rows_valued(sv)]
    s_groups = pick_groups(held, text, groups) if held else []
    common = [g for g in s_groups if g.rows_valued(tv)]
    rel = cmp[3]
    direction = None
    if rel in ("better", "worse"):
        # which way is better comes from the experiment both values are in; a subject from the result rows
        # set against a value outside its experiment is not judged by the sentence's metric words
        if held and not common:
            reason = "value not in the named experiment" if not s_groups else "values from different experiments"
            return claim(cmp, subject, number, start + e, "unresolved", reason, _norm_num(number))
        direction = direction_of(common)
        if direction is None:
            return claim(cmp, subject, number, start + e, "unresolved", "direction unknown", _norm_num(number))
        rel = "gt" if (rel == "better") == (direction == "higher") else "lt"
    note = f" ({direction} is better)" if direction else ""
    correct = f"\"{cmp[4]}\" contradicts the numbers: {subject[2]} {_WHY[rel]} {number.strip()}{note}"
    rows = [r for g in common for r in (*g.rows_valued(sv), *g.rows_valued(tv))]
    if any(g.conflicted(r) for g in common for r in rows):
        return claim(cmp, subject, number, start + e, "unresolved", "conflicting values", _norm_num(number))
    if not _holds(rel, sv, tv):
        return claim(cmp, subject, number, start + e, "contradicted", "", _norm_num(number.rstrip("% ")), correct)
    if len(common) != 1:
        reason = ("not in the result rows" if not held else "value not in the named experiment" if not s_groups
                  else "values from different experiments" if not common else "ambiguous experiment")
        return claim(cmp, subject, number, start + e, "unresolved", reason, _norm_num(number))
    g = common[0]
    if _not_owner(g, sv, subject[5]) or _not_owner(g, tv, t_window):
        return claim(cmp, subject, number, start + e, "unresolved", "value is not the named row's", _norm_num(number))
    return claim(cmp, subject, number, start + e, "verified", "", _norm_num(number))


def _subject_rows(g: Group, value: float, window: str) -> Optional[list[dict]]:
    """The row(s) the subject value belongs to: the main system's when one of them holds it, else the one
    other row that holds it (or the one the text just before it names); None when that is unclear."""
    rows = g.rows_valued(value)
    mine = [r for r in rows if r["primary"]]
    if mine or len(rows) <= 1:
        return mine or rows
    named = named_rows(rows, window)
    return named if len(named) == 1 else None


def _plural_claim(claim, cmp, subject, ev, start, text, groups, direction_of, together=frozenset()) -> dict:
    """Subject value against "the baselines" / "those baselines" / "every other model". "All baselines" are
    the other systems' rows; "all competitors / every system / all rows" are every other row, the main
    system's other modes included, less the subjects compared `together` and, for "all other / the
    remaining …", the rows the sentence already printed."""
    pos, _, end, kind, phrase = ev
    sv = float(subject[0])
    abs_end, number = start + end, _norm_num(subject[2].rstrip("% "))
    held = [g for g in groups if g.rows_valued(sv)]
    cands = pick_groups(held, text, groups)
    if not cands:
        reason = "value not in the named experiment" if held else "not in the result rows"
        return claim(cmp, subject, phrase, abs_end, "unresolved", reason, number)
    window = subject[5]
    options = []
    for g in cands:
        own = _subject_rows(g, sv, window)
        if own is None:
            continue                                # several rows hold the value and none is named
        if kind == "all":
            targets = (g.others if _BASELINE_NOUN.search(phrase)
                       else [r for r in g.rows if r["number"] is not None
                             and not any(same(r["number"], x) for x in together if x != sv)])
            if re.search(r"\b(?:other|remaining|rest)\b", phrase, re.I):
                printed = [float(x.group(1).replace(",", "")) for x in _CMP_NUM.finditer(text, 0, start + pos)]
                targets = [r for r in targets if not any(same(r["number"], x) for x in printed if x != sv)]
        else:
            targets = antecedents(g, text[:start + pos]) or []
        targets = [t for t in targets if not any(t is r for r in own)]
        # "those baselines" after a single named row is not clear; "both" names exactly two
        enough = bool(targets) if kind == "all" else len(targets) >= 2
        if enough and not (phrase.lower().startswith("both") and len(targets) != 2):
            options.append((g, targets))
    if len(options) != 1:
        return claim(cmp, subject, phrase, abs_end, "unresolved", "targets unclear", number)
    g, targets = options[0]
    if _not_owner(g, sv, window):
        return claim(cmp, subject, phrase, abs_end, "unresolved", "value is not the named row's", number)
    rel = cmp[3]
    if rel in ("better", "worse"):
        if g.direction is None:
            return claim(cmp, subject, phrase, abs_end, "unresolved", "direction unknown", number)
        rel = "gt" if (rel == "better") == (g.direction == "higher") else "lt"
    if any(g.conflicted(r) for r in (*g.rows_valued(sv), *targets)):
        return claim(cmp, subject, phrase, abs_end, "unresolved", "conflicting values", number)
    failing = [t for t in targets if not _holds(rel, sv, t["number"])]
    names = ", ".join(f"{t['model']} ({t['value']})" for t in targets)
    if not failing:
        return claim(cmp, subject, f"{phrase}: {names}", abs_end, "verified", "", number)
    note = f" ({g.direction} is better)" if cmp[3] in ("better", "worse") else ""
    wrong = ", ".join(f"{t['model']} ({t['value']})" for t in failing)
    correct = f"\"{cmp[4]} {phrase}\" contradicts the numbers: {subject[2]} {_WHY[rel]} {wrong}{note}"
    return claim(cmp, subject, f"{phrase}: {names}", abs_end, "contradicted", "", number, correct)


def _plain_with_map(seg: str) -> tuple[str, list[int]]:
    """`seg` as the comparison check reads a sentence (spaced decimals joined, citations dropped, stripped),
    and for every character kept its offset in `seg`."""
    chars, idx = seg, list(range(len(seg)))
    for rx, repl in ((_SPACED_DECIMAL, "."), (_CITE, "")):
        out: list[str] = []
        oidx: list[int] = []
        pos = 0
        for m in rx.finditer(chars):
            out.append(chars[pos:m.start()])
            oidx += idx[pos:m.start()]
            if repl:
                out.append(repl)
                oidx.append(idx[m.start() + m.group(0).index(repl)])
            pos = m.end()
        out.append(chars[pos:])
        oidx += idx[pos:]
        chars, idx = "".join(out), oidx
    a, b = len(chars) - len(chars.lstrip()), len(chars.rstrip())
    return chars[a:b], idx[a:b]


def comparison_report(answer: str, evidence: str) -> list[dict]:
    """Every comparison in the answer with its verdict: `verified`, `contradicted` or `unresolved`
    (with a `reason`). Unresolved never counts as verified."""
    groups = comparison_groups(evidence)
    directions = _directions(evidence, groups)
    return [c for seg in _SPLIT_SENTENCES_RE.split(answer)[::2]
            for c in _sentence_claims(_plain_with_map(seg)[0], groups, directions)]


def comparison_contradictions(answer: str, evidence: str) -> list[dict]:
    """[{sentence, number, word, subject, correct, ...}]: comparison words the numbers contradict. `sentence`
    is split and cleaned as `number_provenance` does, so `mark_unverified` can find it; `number` is the
    (normalised) value compared against (the subject's, for "the baselines")."""
    return [c for c in comparison_report(answer, evidence) if c["verdict"] == "contradicted"]


def remove_contradicted(answer: str, evidence: str) -> tuple[str, list[dict]]:
    """(answer, removed): every comparison the numbers contradict is taken out, keeping the facts. Where the
    compared values are printed, only the comparison word goes ("attains 0.137, compared with MinerU2.0's
    0.133"); "also lower than the baselines" goes as a whole. Citations inside a removed span stay."""
    groups = comparison_groups(evidence)
    directions = _directions(evidence, groups)
    parts = _SPLIT_SENTENCES_RE.split(answer)
    removed: list[dict] = []
    for k in range(0, len(parts), 2):
        seg = parts[k]
        plain, idx = _plain_with_map(seg)
        claims = _sentence_claims(plain, groups, directions)
        by_word: dict[tuple[int, int], list[dict]] = defaultdict(list)
        for c in claims:
            by_word[c["word_span"]].append(c)
        for (ws, we), cs in sorted(by_word.items(), reverse=True):   # right to left: offsets stay valid
            bad = [c for c in cs if c["verdict"] == "contradicted"]
            if not bad or any(c.get("kind") == "superlative" and not c.get("removable") for c in bad):
                continue
            lead, end = min(c["lead"] for c in cs), max(c["end"] for c in cs)
            if re.search(r"\d", plain[we:end]):
                a, b = idx[lead], idx[we - 1] + 1
                repl = (", " if plain[lead:ws].lstrip().startswith(",") else " " if lead < ws else "") + "compared with"
            else:
                a, b = idx[lead], idx[end - 1] + 1
                repl = "".join(m.group(0) for m in _CITE.finditer(seg[a:b]))
            removed.append({"sentence": plain, "removed": seg[a:b].strip(), "replaced_by": repl.strip(),
                            "correct": [c["correct"] for c in bad]})
            seg = seg[:a] + repl + seg[b:]
        parts[k] = seg
    return "".join(parts), removed


# ─────────────────────────────────────────────
# CITATION CAP — at most a few ids per sentence, the ones that hold its numbers (FYP-101)
# ─────────────────────────────────────────────
MAX_CITATIONS_PER_SENTENCE = 4
_CITE_GROUP = re.compile(r"\[([EG]\d+(?:\s*,\s*[EG]?\d+)*)\]")


def _group_ids(group: str) -> list[str]:
    ids, prefix = [], "E"
    for part in re.split(r"\s*,\s*", group):
        if part[:1] in "EG":
            prefix = part[0]
            ids.append(part)
        else:
            ids.append(prefix + part)
    return ids


def evidence_block_numbers(evidence: str) -> dict[str, set[str]]:
    """Evidence id ("E3", "G12") → the normalised numbers its block prints."""
    starts = [(m.start(), m.group(1)) for m in _EV_BLOCK.finditer(evidence)] + [(len(evidence), "")]
    return {eid: evidence_numbers(_SPACED_DECIMAL.sub(".", evidence[a:b]))
            for (a, eid), (b, _) in zip(starts, starts[1:])}


def _keep_citations(sentence: str, keep: set[str]) -> str:
    """`sentence` with only the `keep` ids cited, each once, where it first stood."""
    seen: set[str] = set()

    def rewrite(m: re.Match) -> str:
        ids = [i for i in _group_ids(m.group(1)) if i in keep and i not in seen]
        seen.update(ids)
        return "".join(f"[{i}]" for i in ids)

    return re.sub(r"\s+(?=\s)", "", _CITE_GROUP.sub(rewrite, sentence)).replace(" .", ".")


def cap_citations(answer: str, evidence: str, cap: int = MAX_CITATIONS_PER_SENTENCE) -> tuple[str, list[dict]]:
    """(answer, [{sentence, kept, dropped}]): a sentence citing more than `cap` ids keeps the ones whose
    evidence holds most of its numbers (ties: first cited first), each once, in its original order."""
    blocks = evidence_block_numbers(evidence)
    parts = _SPLIT_SENTENCES_RE.split(answer)
    capped: list[dict] = []
    for k in range(0, len(parts), 2):
        seg = parts[k]
        cited = list(dict.fromkeys(i for g in _CITE_GROUP.finditer(seg) for i in _group_ids(g.group(1))))
        if len(cited) <= cap:
            continue
        numbers = set(_sentence_numbers(_CITE.sub("", _SPACED_DECIMAL.sub(".", seg))))
        ranked = sorted(cited, key=lambda i: (-len(numbers & blocks.get(i, set())), cited.index(i)))
        keep = set(ranked[:cap])
        parts[k] = _keep_citations(seg, keep)
        capped.append({"sentence": _CITE.sub("", seg).strip()[:200], "kept": [i for i in cited if i in keep],
                       "dropped": [i for i in cited if i not in keep]})
    return "".join(parts), capped


_NAME_BEFORE = re.compile(r"[A-Za-z][-/]?$")


def split_name_numbers(mismatches: Sequence[dict]) -> tuple[list[dict], list[dict]]:
    """(kept, dropped). A mismatch is dropped when every occurrence of its number in its sentence is part of
    a name token: joined to letters directly or by a hyphen / slash with no space ("ResNet-50",
    "EfficientNetB7", "gpt-4", "ViT-B/16"). "50 epochs", "IoU 0.857" and "94.4%" stay."""
    kept, dropped = [], []
    for mm in mismatches:
        sent = mm.get("sentence", "")
        spots = list(re.finditer(rf"(?<![\d.,]){re.escape(str(mm.get('number', '')))}(?!\d|[.,]\d)", sent))
        if spots and all(_NAME_BEFORE.search(sent[:m.start()]) for m in spots):
            dropped.append(mm)
        else:
            kept.append(mm)
    return kept, dropped


def row_check(answer: str, evidence: str, checker: Optional[LLM], failures: Optional[list] = None,
              name_numbers: Optional[list] = None) -> tuple[list[dict], int]:
    """(mismatches, numbers checked). Without a checker, returns only the deterministic mismatches.
    `failures`, when given, receives the error of a checker call that failed (the LLM part never ran).
    A mismatch whose number is only part of a model name (`split_name_numbers`) is dropped; `name_numbers`,
    when given, receives those."""
    bad, n_checked = _row_mismatches(answer, evidence, checker, failures)
    bad, dropped = split_name_numbers(bad)
    if name_numbers is not None:
        name_numbers.extend(dropped)
    return bad, n_checked


def _row_mismatches(answer: str, evidence: str, checker: Optional[LLM],
                    failures: Optional[list] = None) -> tuple[list[dict], int]:
    prov = number_provenance(answer, evidence)
    n_checked = sum(len(p["numbers"]) for p in prov)
    definite = [d for p in prov for d in p["definite"]] + paren_pair_mismatches(answer, evidence)
    for d in comparison_owner_mismatches(answer, evidence):           # FYP-132
        if not any(x["sentence"] == d["sentence"] and x["number"] == d["number"] for x in definite):
            definite.append(d)
    if not prov or checker is None:
        return definite, n_checked
    if not any(n not in prose_numbers(evidence) for p in prov for n in p["numbers"]):
        return definite, n_checked
    # A number the prose also prints ("a global batch size of 640") is supported there; that
    # it equals some table cell (a 640×640 resolution) is a coincidence, and asking the judge
    # about it produced most false alarms. Such numbers still count for the deterministic rule.
    prose = prose_numbers(evidence)
    items, index = [], []
    for p in prov:
        hint = "".join(f"\n  NOTE: {c}" for c in p["conflicts"])
        for n, desc in p["numbers"].items():
            if n in prose:
                continue
            index.append((p["sentence"], n))
            cells = "\n".join(f"    - {d}" for d in desc)
            items.append(f"[{len(index) - 1}] SENTENCE: {p['sentence']}\n  NUMBER {n} appears in:\n{cells}{hint}")
    try:
        res = checker.generate(ROWCHECK_PROMPT.format(items="\n\n".join(items)), system=ROWCHECK_SYSTEM,
                               schema=RowVerdicts, max_tokens=2500)
    except LLMUnavailable as e:
        _log.warning(f"   row check: LLM unavailable ({str(e)[:120]}), deterministic part only")
        if failures is not None:
            failures.append(str(e)[:200])
        return definite, n_checked
    bad = list(definite)
    for v in res.parsed.verdicts:
        if v.verdict == "MISMATCH" and 0 <= v.id < len(index):
            sent, n = index[v.id]
            if not any(b["sentence"] == sent and b["number"] == n for b in bad):
                bad.append({"sentence": sent, "number": n, "correct": v.correct})
    return bad, n_checked


# ─────────────────────────────────────────────
# UNVERIFIED NUMBERS — marked in the text, diagnosed against the corpus
# ─────────────────────────────────────────────
# A number that survives its repair (still not in the evidence, or still on the wrong table row) is
# kept, with UNVERIFIED_MARK right after it, and described in `info["unsupported_kept"]`.
# `main` then says why the evidence lacked it (diagnose_unsupported). Docs: docs/agents/generation.md.
MAX_KEPT_CHUNK_IDS = 5
_SPLIT_SENTENCES = r"(?<=[.!?])\s+(?=[A-Z(])"          # as number_provenance splits an answer
_SPLIT_SENTENCES_RE = re.compile(f"({_SPLIT_SENTENCES})")
_SPLIT_LINES_RE = re.compile(f"({_SPLIT_SENTENCES}|\\n+)")


def mark_unverified(text: str, bad: Sequence[str], mismatches: Sequence[dict],
                    by_line: bool = False, comparisons: Sequence[dict] = ()) -> tuple[str, list[dict]]:
    """
    `text` with UNVERIFIED_MARK after every occurrence of a number in `bad` (normalised numbers not in
    the evidence) and after the number of each row mismatch (`{sentence, number}`, the sentence as
    `number_provenance` writes it), plus what was marked: `[{sentence, number, kind}]` with kind
    "not_in_evidence", "row_mismatch" or "comparison" (a value a comparison word contradicts,
    `comparison_contradictions`), one per number per sentence. `by_line` also splits at newlines
    (the synthesis has one sentence per line). Citation markers are skipped; a `%` stays with its number.
    """
    if not bad and not mismatches and not comparisons:
        return text, []
    text = _SPACED_DECIMAL.sub(".", text)
    bad_set = set(bad)
    rows: dict[str, set[str]] = defaultdict(set)
    for mm in mismatches:
        rows[mm["sentence"]].add(mm["number"])
    contradicted: dict[str, set[str]] = defaultdict(set)
    for cc in comparisons:
        contradicted[cc["sentence"]].add(cc["number"])
    parts = (_SPLIT_LINES_RE if by_line else _SPLIT_SENTENCES_RE).split(text)
    kept: list[dict] = []
    for k in range(0, len(parts), 2):                  # odd entries are the separators
        seg = parts[k]
        plain = _CITE.sub("", seg).strip()
        cites = [(m.start(), m.end()) for m in _CITE.finditer(seg)]
        seen: set[str] = set()
        out, pos = [], 0
        for m in _ANSWER_NUM.finditer(seg):
            if any(a <= m.start() < b for a, b in cites):
                continue
            n = _norm_num(m.group(0))
            kind = ("row_mismatch" if n in rows.get(plain, ()) else "comparison" if n in contradicted.get(plain, ())
                    else "not_in_evidence" if n in bad_set else "")
            if not kind:
                continue
            if n not in seen:
                seen.add(n)
                kept.append({"sentence": plain, "number": n, "kind": kind})
            end = m.end() + (seg[m.end():m.end() + 1] == "%")
            if seg[end:].lstrip().startswith(UNVERIFIED_MARK.strip()):
                continue                               # already marked (the synthesis copied it)
            nxt = seg[end:end + 1]
            out.append(seg[pos:end] + UNVERIFIED_MARK + (" " if nxt and (nxt.isalnum() or nxt == "(") else ""))
            pos = end
        parts[k] = "".join(out) + seg[pos:]
    missed = [x for x in (*mismatches, *comparisons)
              if not any(e["sentence"] == x["sentence"] and e["number"] == x["number"] for e in kept)]
    if missed:
        _log.warning(f"   ⚠ {len(missed)} row mismatch(es) / comparison(s) not located in the text, left unmarked")
    return "".join(parts), kept


def number_index(chunks: Iterable) -> dict[str, list[str]]:
    """Normalised number → ids of the chunks whose text contains it (corpus order). The same
    tokenisation `unsupported_numbers` applies to the evidence."""
    index: dict[str, list[str]] = defaultdict(list)
    for c in chunks:
        for n in sorted(evidence_numbers(c.text)):
            index[n].append(c.id)
    return index


def diagnose_unsupported(kept: Sequence[dict], index: dict[str, list[str]], candidates: Sequence[dict],
                         limit: int = MAX_KEPT_CHUNK_IDS) -> list[dict]:
    """
    Adds `where_found`, `chunk_ids` (at most `limit`) and `status` to each `answer_field` entry, from
    a text search over the paper's chunks (`number_index`) and the field's retrieval `candidates`
    (`retrieve`'s trace). Pure: no model, no Neo4j. `where_found`:
      not_in_corpus            the number is in no chunk or figure text;
      in_corpus_not_candidate  it is in some chunk, but none was a candidate: a retrieval miss;
      candidate_dropped        it is in a candidate that was not chosen; `status` says why;
      in_evidence_other_row    a row mismatch: the number is in the evidence, on another row;
      comparison_contradicted  the number is in the evidence; the comparison word next to it is wrong;
      in_other_field_evidence  only for the synthesis: it is in some field's chosen evidence.
    """
    status = {c["id"]: c["status"] for c in candidates}
    rank = {c["id"]: i for i, c in enumerate(candidates)}
    out = []
    for e in kept:
        ids = index.get(e["number"], [])
        in_cand = sorted((i for i in ids if i in status), key=rank.__getitem__)
        dropped = [i for i in in_cand if status[i] != "chosen"]
        why = None
        if e["kind"] in ("row_mismatch", "comparison"):
            where = "in_evidence_other_row" if e["kind"] == "row_mismatch" else "comparison_contradicted"
            ordered = sorted(in_cand, key=lambda i: status[i] != "chosen") + [i for i in ids if i not in status]
        else:
            ordered = in_cand + [i for i in ids if i not in status]
            if not ids:
                where = "not_in_corpus"
            elif not in_cand:
                where = "in_corpus_not_candidate"
            elif dropped:
                where, why = "candidate_dropped", status[dropped[0]]
            else:
                where = "in_other_field_evidence"
        out.append({**e, "where_found": where, "chunk_ids": ordered[:limit], "status": why})
    return out


def unsupported_summary(kept_by_field: dict[str, list[dict]]) -> dict:
    """Counts over the diagnosed entries (`field_contexts[f]["unsupported_kept"]`, and "synthesis")."""
    rows = [(f, e) for f, entries in kept_by_field.items() for e in entries]
    nested: dict[str, Counter] = defaultdict(Counter)
    for f, e in rows:
        nested[f][e["where_found"]] += 1
    return {"total": len(rows),
            "by_where_found": dict(Counter(e["where_found"] for _, e in rows)),
            "by_kind": dict(Counter(e["kind"] for _, e in rows)),
            "by_field": {f: sum(c.values()) for f, c in nested.items()},
            "by_field_where_found": {f: dict(c) for f, c in nested.items()}}


def _rewrite_to_fit(field_name: str, plan: Sequence[PlannedFact], user: str, system: str, llm: LLM,
                    evidence: str, draft: str, answer: str, fit: Any, info: dict, reserve: int = 0,
                    spec: Optional[dict] = None) -> str:
    """One bounded coverage rewrite for trimmed, never-written or partial required planned facts.
    The shared FYP-126 budget is one call; uncertain misattribution alone remains diagnostic.
    `spec`: the field answer's own limits (`writer_contract` with its CHECKLIST). A statement plan beside
    table rows sizes the answer for both; the rewrite gets the same limits, or it is asked to fit fewer
    words than the answer it rewrites, drops the rows' values and has no room to extend the answer.

    FYP-133: the prompt gives each required fact its share of the word limit, because a rewrite that
    ignored the limit lost the same sentence to the cap again. If the rewrite is still over the limits,
    `combine_answers` picks the best subset from its sentences and the draft's, with no further call.
    Keep only a complete response within both output limits that states more required facts, preserves
    matched parts, and passes quantity, plan attribution, deterministic row and comparison checks.
    Otherwise record the rejection and retain `answer`. Normal checks run on whichever answer is kept."""
    spec = writer_contract(field_name, plan) if spec is None else spec
    if not spec or not draft.strip() or draft.startswith("Error:"):
        return answer
    gaps = coverage_report(plan, _answer_sentences(draft), _answer_sentences(answer), _answer_sentences(answer))
    trimmed, never = gaps["required"]["trimmed"], gaps["required"]["never_written"]
    partial = gaps["required"]["partial"]
    if not (trimmed or never or partial):
        return answer
    by_id = {f.id: f for f in plan}
    n_required = sum(f.priority == "required" for f in plan)
    per_fact = max(1, spec["max_words"] // n_required)

    def listed(ids: list[str]) -> str:
        return "; ".join(f"{i} [{by_id[i].eid}] " + ", ".join(by_id[i].parts) for i in ids)

    problems = []
    if trimmed:
        problems.append(f"It is longer than {spec['max_words']} words or {spec['max_sentences']} sentences, so the "
                        f"length limit removes these required facts: {listed(trimmed)}.")
    if never:
        problems.append(f"It leaves out these required facts: {listed(never)}.")
    if partial:
        problems.append(f"It states only part of these required facts: {listed(partial)}.")
    record: dict[str, Any] = {"trimmed": trimmed, "never_written": never, "words_per_fact": per_fact}
    if partial:
        record["partial"] = partial
    # `claims/1`: a fact is kept with its key terms, not only its values (FYP-203)
    claims = any(f.terms for f in plan)
    keep_parts = "subject, stage, number, unit, key terms" if claims else "subject, stage, number, unit"
    clause = "one clause with its values and key terms" if claims else "one short clause"
    try:
        res = llm.generate(
            user + f"\n\nYOUR PREVIOUS ANSWER:\n{draft}\n\n" + " ".join(problems)
            + f"\nRewrite the answer in at most {spec['max_words']} words and {spec['max_sentences']} sentences, "
              f"keeping every required fact of the FACT PLAN with its {keep_parts} and evidence id. "
              f"Word budget: {spec['max_words']} words for {n_required} required facts is about {per_fact} words "
              f"each, and facts that share a sentence share its words. Give each required fact {clause}, "
              "join related facts into one clause, and drop optional facts, restatements and remarks about what "
              "the excerpts do not cover. Over the limit, whole sentences are dropped, starting with those that "
              "state the fewest required facts. "
              "State nothing the evidence does not. Keep the [E#]/[G#] citations.",
            system=system, max_tokens=writer_tokens(llm), keep=reserve)
    except LLMUnavailable as e:
        _skipped(info, "fact_rewrite", e)
        _log.error(f"Fact rewrite for '{field_name}' failed: {e}")
        info["fact_rewrite"] = {**record, "error": str(e)[:300]}
        return answer
    text = _normalise_citations(res.text, set(_EV_BLOCK.findall(evidence)))
    candidate, cut = trim_to_length(field_name, text, plan, spec)
    before, after = required_written(plan, _answer_sentences(answer)), required_written(plan, _answer_sentences(candidate))
    chosen = None
    if cut and not text.startswith("Error:"):
        merged, left_out = combine_answers(field_name, text, draft, plan, spec)
        merged_n = required_written(plan, _answer_sentences(merged))
        if merged_n > after:
            candidate, after, chosen = merged, merged_n, (merged, left_out)
            record["combined"] = True
    stages = plan_stages(plan)
    paper_plan = any(f.requirement == PAPER_FACT for f in plan)
    checks_before = {f.id: check_fact(f, _answer_sentences(answer), stages) for f in plan}
    evidence_quantities = [q for q, _ in quantities(evidence)]
    kept_quantities = [q for q, _ in quantities(answer)]
    kept_names = model_names(answer)

    def number_problems(text_: str) -> set[tuple[str, ...]]:
        """What the deterministic number checks flag, keyed by the number, not the sentence wording."""
        out: set[tuple[str, ...]] = {
            ("quantity", q.text) for q, _ in quantities(text_)
            if not any(same_quantity(source, q) for source in evidence_quantities)}
        out |= {("unsupported", n) for n in unsupported_numbers(text_, evidence)}
        out |= {("row", str(r.get("number"))) for r in row_check(text_, evidence, None)[0]}
        out |= {("comparison", str(c.get("word")), str(c.get("number")))
                for c in comparison_contradictions(text_, evidence)}
        return out

    # A problem the kept answer already has is not the rewrite's: the checks after the gate remove or mark it
    # either way (Attention 2026-11-15: a flattened "1.2 · 1021" in the kept comparisons answer made every
    # rewrite of it fail `numbers`).
    known_problems = number_problems(answer)

    # Improving one fact must not discard previously matched parts or introduce wrong attribution. An issue
    # the kept answer already has (a restated fact cited to another item that states it) does not block, nor
    # does a new citation issue on a quantity-less fact the kept answer did not state in full: its named terms
    # ("BLEU", a benchmark) cited to another passage are not a number given to the wrong row (Attention
    # 2026-11-13: an evaluation rewrite that stated 5 of 7 required facts instead of 1 was rejected for it).
    def faults(text_: str) -> set[str]:
        checks = {f.id: check_fact(f, _answer_sentences(text_), stages) for f in plan}
        out = set()
        for f in plan:
            was, now = checks_before[f.id], checks[f.id]
            if not set(was.matched) <= set(now.matched):
                out.add("lost_parts")
            if set(now.issues) - set(was.issues) and (f.quantities or was.status == "written"):
                out.add("misattribution")
        stated = [q for q, _ in quantities(text_)]
        # A value outside the plan (a dataset size, a checkpoint count) is content the cue-word plan cannot
        # judge. A plan of verified paper facts is the content list: the values it does not hold are the ones
        # a first draft spent its words on instead of the required facts.
        if not paper_plan and any(not any(same_quantity(q, a) for a in stated) for q in kept_quantities):
            out.add("lost_values")
        # The same for a model or method name: a rewrite accepted whole dropped the kept answer's "Hallo2 and
        # FantasyTalking" sentence, which no plan part held (writer_underwrite_review.md, gt-027). With the
        # fault, the rewrite's new facts can still join the kept answer (`extend_answer`).
        if not paper_plan and any(not names_term(text_, n) for n in kept_names):
            out.add("lost_names")
        if required_written(plan, _answer_sentences(text_)) <= before:
            out.add("no_gain")
        max_words, max_sentences = grown_limits(spec)
        if _words(text_) > max_words or len(_answer_sentences(text_)) > max_sentences:
            out.add("length")
        if number_problems(text_) - known_problems:
            out.add("numbers")
        return out

    usable = not res.truncated and not text.startswith("Error:")
    found = faults(candidate) if usable else {"unusable"}
    accepted = not found
    if found and usable:
        # A rewrite with any fault is mined, not discarded: the kept answer plus the rewrite's sentences that
        # state planned facts it lacks (`extend_answer`). Each sentence is admitted only if the answer with it
        # has no fault but the missing gain (a wrong number, a misattribution, a lost part are refused one
        # sentence at a time), and the result must pass every check. Paper2Video 2026-11-16: a results
        # rewrite stating 5 of 5 required facts was discarded for one contradicted sentence.
        merged, left_out = extend_answer(answer, text, plan, spec,
                                         admit=lambda s: not faults(" ".join(s)) - {"no_gain"})
        if not faults(merged):
            candidate, chosen, accepted = merged, (merged, left_out), True
            record["extended"] = True
    if found and not accepted:
        record["rejected"] = sorted(found)
    after = required_written(plan, _answer_sentences(candidate))
    record.update(required_written=[before, after], accepted=accepted)
    info["fact_rewrite"] = record
    if accepted:
        _log.info(f"   ✎ '{field_name}': rewrite keeps {after} required facts (was {before})")
        return fit(text, "fact_rewrite", chosen, res=res)
    info["drafts"].append({"call": "fact_rewrite", "text": text, "trimmed_sentences": len(cut), "accepted": False,
                           **({"truncated": True} if res.truncated else {})})
    return answer


def length_record(res: LLMResult, call: str) -> Optional[dict]:
    """For the debug file and the processing review: a call that hit the token limit. `retried`: the
    LLM client retried it once with a larger budget; `truncated`: the answer kept is still cut off."""
    if not (res.truncated or res.length_retry):
        return None
    return {"call": call, "model": res.model, "finish_reason": res.finish_reason,
            "retried": res.length_retry, "truncated": res.truncated}


def subject_lines(primary: str, proposed: str = "") -> str:
    """The prompt's lines naming what the paper is about. A proposed method that differs from the primary
    model (`proposed_from_rows`) is named first, so the writer reads the method's passages as the paper's
    own; otherwise the single auto-detected line, unchanged."""
    if proposed and proposed.casefold() != (primary or "").casefold():
        return (f"Proposed method/system (named in the title): {proposed}\n"
                f"Main model in the reported results (auto-detected): {primary or 'unknown'}\n")
    return f"Likely main model/system (auto-detected): {primary or 'unknown'}\n"


# A results / comparisons plan of statements (fact_plan "Statements") must add to the CHECKLIST's rows, not
# replace them: on the 2026-11-15 live Attention run the five planned outcome sentences took the answer and it
# dropped EN-FR 41.8 BLEU and every baseline score (222 -> 120 words, 0 sentences cut).
# A plan of paper facts (fact_inventory.py) is the answer's content. Without this line the results and
# comparisons contracts won: the first draft listed whole table rows and the length cap then cut the planned
# findings (Paper2Video, 2026-11-17: 6 of 7 required comparison facts lost to the cap).
FACTS_FIRST = (
    "Build the answer from the required facts, in their order, one clause each. Give a table value only where "
    "a fact states it: do not list the other columns of a row."
)
ROWS_FIRST = (
    "The CHECKLIST rows come first: report each row's values with its model and condition, as before. The "
    "statement facts add the points the prose makes about those results; they never replace a row."
)


def field_prompt(field_name: str, question: str, title: str, primary: str, evidence: str,
                 fact_plan: bool = True, proposed: str = "", *, inventory: Sequence = (),
                 ids: Optional[Mapping] = None, words: Optional[int] = None,
                 claimed: Optional[Collection[str]] = None,
                 review: bool = False) -> tuple[str, str, list[PlannedFact], str]:
    """Exact writer prompt assembly, shared with preflight/packing; no model or references.
    `inventory`: the paper's verified facts (`fact_inventory.extract`) and `ids` the evidence's E# → passage
    id; the field's plan then comes from them (`fact_inventory.field_plan`), and from the cue-word plan only
    when they hold nothing for this field's evidence. `words`: the field's `plan/2` word limit (`field_words`).
    With `review` (a literature review, `paper_kind`), the prompt says so, asks the review-shaped question and
    has no main system, contract, checklist, FACT PLAN or computed comparisons."""
    if review:
        user = (f"Paper: {title or 'unknown'}\n"
                f"Paper kind: literature review (it proposes no model of its own)\n"
                f"Question: {paper_kind.REVIEW_QUESTIONS.get(field_name, question)}\n\nEVIDENCE\n{evidence}")
        return user, field_system(field_name, review=True), [], ""
    user = (f"Paper: {title or 'unknown'}\n"
            f"{subject_lines(primary, proposed)}"
            f"Question: {question}\n\nEVIDENCE\n{evidence}")
    checklist = evidence_checklist(field_name, evidence, primary)
    plan: list[PlannedFact] = []
    if fact_plan and inventory:
        # A field without a contract (abstract, contributions, conclusion…) restates the paper: five required
        # facts keep it near its usual length; a contract field may keep PLAN_MAX_REQUIRED.
        cap = PLAN_MAX_REQUIRED if field_name in FIELD_CONTRACTS else STATEMENT_MAX_REQUIRED
        plan = fact_inventory.field_plan(field_name, evidence, ids or {}, inventory, cap,
                                         values_first=field_name in NUMERIC_FIELDS, claimed=claimed)
    if plan:
        # The checklist and a plan of paper facts both ask for table values. Given both, the writer listed
        # whole rows and skipped the findings (Paper2Video, 2026-11-17: 0 of 12 required facts kept). The
        # inventory's facts already hold the rows the paper discusses, so the checklist is left out.
        checklist = ""
    elif fact_plan:
        plan = build_plan(field_name, evidence, proposed or primary, claims=fact_claims_on())
    if checklist:
        user += f"\n\n{CHECKLIST_HEADINGS[FIELD_CONTRACTS[field_name]['checklist']]}\n{checklist}"
    if plan:
        user += f"\n\n{plan_prompt(plan)}"
        if plan[0].requirement == PAPER_FACT:
            user += f"\n{FACTS_FIRST}"
        if checklist and any(f.claim and f.claim.kind == "statement" for f in plan):
            user += f"\n{ROWS_FIRST}"
    facts_block = comparison_prompt(comparison_groups(evidence)) if field_name in COMPARISON_FIELDS else ""
    if facts_block:
        user += f"\n\n{facts_block}"
    return user, field_system(field_name, writer_contract(field_name, plan, checklist, words)), plan, facts_block


POLICY_WRITER_TOKENS = 2400   # a writer call's output allocation under an expanded (Gemini) policy


def writer_tokens(llm: LLM) -> int:
    return POLICY_WRITER_TOKENS if evidence_policy(getattr(llm, "chain", [])).name != "legacy" else FIELD_MAX_TOKENS


def budget_field(field_name: str, question: str, title: str, primary: str, chunks: list[dict],
                 figures: list[dict], facts: list[GraphFact], policy: EvidencePolicy,
                 proposed: str = "", inventory: Sequence = ()) -> tuple:
    """Budget rendered evidence, headers, checklist, fact plan, instructions, output and repair room.
    Drop whole evidence items; oversized passages never bypass the final allocation. The passages the
    field's inventory facts come from (`fact_inventory.sources`) are dropped last."""
    chunks, figures, facts = list(chunks), list(figures), list(facts)
    protected = set(fact_inventory.sources(inventory, field_name)) if inventory else set()
    excluded = []
    while True:
        evidence, ids = build_evidence(chunks, figures, facts)
        prompt, system, _, _ = field_prompt(field_name, question, title, primary, evidence, proposed=proposed,
                                            inventory=inventory, ids=ids)
        try:
            record = policy.check(prompt, system, POLICY_WRITER_TOKENS + policy.repair_reserve)
            return chunks, figures, facts, {**record, "excluded": excluded}
        except ValueError:
            # Largest item first avoids dropping several small complementary passages for one
            # oversized block. Ties prefer dropping lower-ranked/later evidence. A fact-source passage
            # sorts below every other item.
            choices = [(len(c.get("text", "")) - (10**9 if c.get("id") in protected else 0), "chunk", n)
                       for n, c in enumerate(chunks)]
            choices += [(len(f.get("text", "")) - (10**9 if f.get("id") in protected else 0), "figure", n)
                        for n, f in enumerate(figures)]
            choices += [(len(str(f)), "graph", n) for n, f in enumerate(facts)]
            if not choices:
                raise ValueError("summary instructions alone exceed prompt allocation") from None
            _, kind, n = max(choices)
            item: dict | GraphFact = facts.pop(n) if kind == "graph" else (chunks if kind == "chunk" else figures).pop(n)
            excluded.append({"kind": kind, "id": item.get("id") if isinstance(item, dict) else str(item),
                             "reason": "rendered_prompt_budget"})


REFUSAL_REPAIR_PROMPT = (
    "\n\nYOUR PREVIOUS ANSWER:\n{answer}\n\nIt opens by saying the excerpts do not cover the question. The "
    "excerpts above are from this paper. Answer the question from what they do state, citing [E#]/[G#]. "
    "Do not open with what the excerpts lack; if a part of the question is truly not in them, say so in "
    "one short final sentence. Copy every number from the evidence; never guess.")
# `plan/1` asks for no sentence about what the excerpts lack (`_PLAN_ABSENCE_RULE`), the retry included.
_REFUSAL_CLOSING = "; if a part of the question is truly not in them, say so in one short final sentence."
assert _REFUSAL_CLOSING in REFUSAL_REPAIR_PROMPT


def _refusal_repair(field_name: str, user: str, system: str, llm: LLM, evidence: str, known: set,
                    answer: str, plan: Sequence[PlannedFact], fit: Callable[..., str], info: dict,
                    reserve: int, spec: Optional[dict] = None) -> str:
    """One bounded retry of an answer that opens with "the excerpts do not cover…" (`opens_with_refusal`).
    The retry is kept only when it no longer opens with a refusal and has no more numbers the evidence
    lacks than the refusal; otherwise the first answer stands. `info["refusal_repair"]` records the
    outcome, and a rejected retry is in `drafts` with `accepted: False`."""
    _log.warning(f"   ⚠ '{field_name}': the answer opens with 'the excerpts do not cover' — retrying once")
    try:
        prompt = REFUSAL_REPAIR_PROMPT
        if contract_version() in PLAN_CONTRACTS:
            prompt = prompt.replace(_REFUSAL_CLOSING, " and leave out what they do not state.")
        res = llm.generate(user + prompt.format(answer=answer), system=system,
                           max_tokens=writer_tokens(llm), keep=reserve)
    except LLMUnavailable as e:
        _skipped(info, "refusal_repair", e)
        info["refusal_repair"] = {"accepted": False, "reason": "unavailable"}
        return answer
    text = _normalise_citations(res.text, known)
    candidate, cut = trim_to_length(field_name, text, plan, spec)
    reason = ("empty" if not candidate.strip() else "still refuses" if opens_with_refusal(candidate)
              else "unsupported numbers"
              if len(unsupported_numbers(candidate, evidence)) > len(unsupported_numbers(answer, evidence))
              else "")
    if reason:
        info["refusal_repair"] = {"accepted": False, "reason": reason}
        info["drafts"].append({"call": "refusal_repair", "text": text, "trimmed_sentences": len(cut),
                               "accepted": False, **({"truncated": True} if res.truncated else {})})
        return answer
    info["refusal_repair"] = {"accepted": True}
    return fit(text, "refusal_repair", res=res)


def _skipped(info: dict, call: str, error: LLMUnavailable) -> None:
    """FYP-176: record an optional call the request allowance kept for the run's planned calls."""
    if isinstance(error, AttemptReserved):
        info.setdefault("optional_calls_skipped", []).append({"call": call, "reason": str(error)[:200]})


def _cited(text: str) -> set[str]:
    return {i for g in _CITE_GROUP.findall(text) for i in _group_ids(g)}


def drop_added_sentences(before: str, after: str, flagged: Iterable[str] = ()) -> tuple[str, list[str]]:
    """`after` (a repair of `before`) without the sentences the repair added, and those sentences.

    A repair call is asked to correct listed problems. gpt-oss-120b also used it as a second draft: on
    the ensemble paper (2026-11-11) it appended "an IoU of 0.931 % at the optimal threshold of 0.5133",
    two numbers of different experiments joined from an evidence block the first answer never cited,
    and that sentence was kept. A sentence is new when it states numbers, none of which `before` states,
    and cites nothing `before` cites: a correction usually keeps a number or a source of the sentence it
    corrects. A new sentence may still replace a sentence of `before` that held a `flagged` number and
    whose numbers are all gone from `after` ("77M pages [E1]" corrected to "30M pages [E4]"); new
    sentences beyond those are the additions. Only removes text; a sentence without numbers is never
    dropped."""
    def numbers(text: str) -> set[str]:
        return set(_sentence_numbers(_CITE.sub("", text)))

    had_numbers, had_cites, has_numbers, wrong = numbers(before), _cited(before), numbers(after), set(flagged)
    replaceable = sum(1 for sent in _answer_sentences(before)
                      if numbers(sent) & wrong and not numbers(sent) & has_numbers)
    kept, added = [], []
    for sent in _answer_sentences(after):
        new = numbers(sent) and not numbers(sent) & had_numbers and not _cited(sent) & had_cites
        if new and replaceable:
            replaceable -= 1
        elif new:
            added.append(sent)
            continue
        kept.append(sent)
    return (" ".join(kept), added) if added else (after, [])


def answer_field(field_name: str, question: str, title: str, primary: str, evidence: str,
                 llm: LLM, verify: bool, checker: Optional[LLM] = None,
                 fact_plan: bool = True, fact_rewrite: bool = True, reserve: int = 0,
                 proposed: str = "", *, inventory: Sequence = (),
                 ids: Optional[Mapping] = None, budget_left: Optional[int] = None,
                 words: Optional[int] = None,
                 claimed: Optional[Collection[str]] = None,
                 review: bool = False) -> tuple[str, dict]:
    """One field's answer and its debug `info`. With `fact_plan`, a field that has requirements
    (`fact_plan.FIELD_REQUIREMENTS`) gets a FACT PLAN in its prompt, the length cap keeps the sentences
    that state planned facts (FYP-126), and `info` records the plan and which planned facts the answer
    kept, lost to the cap or never wrote (FYP-131). With `fact_rewrite`, one bounded call can recover
    trimmed, never-written or partial required facts within the limits; retain only a safe coverage
    improvement (`info["fact_rewrite"]`). Disable rewriting for diagnostic-only matching. `reserve`: the
    writer calls still planned after this field (later fields, synthesis); the recovery and repair calls
    leave that many attempts of a configured request allowance unspent (`llm_client` `keep`, FYP-176).
    `proposed`: the method the title names, when it is not `primary` (`subject_lines`).
    `inventory`, `ids`: the paper's verified facts and the evidence's E# → passage id (`field_prompt`).
    `budget_left`: the summary's words this field may use (`summary_room`); a `plan/1` answer may grow past
    its limits into them by sentences that state facts no kept sentence states (`with_spare`, FYP-204).
    `words`: under `plan/2`, the field's word limit from the summary budget (`size_fields`, `field_words`).
    With `review` (a literature review, `paper_kind`), the prompt says so, asks the review-shaped question and
    has no main system, contract, checklist, FACT PLAN or computed comparisons: every number in the evidence
    belongs to a cited study."""
    if not evidence.strip():
        return "Insufficient context to answer this question.", {"unsupported": []}
    user, system, plan, facts_block = field_prompt(field_name, question, title, primary, evidence, fact_plan,
                                                   proposed=proposed, inventory=inventory, ids=ids, words=words,
                                                   claimed=claimed, review=review)
    checklist = "" if review else evidence_checklist(field_name, evidence, primary)
    spec = with_spare(writer_contract(field_name, plan, checklist, words), budget_left)
    info: dict = {"repaired": False}
    if facts_block:
        info["comparison_facts"] = facts_block
    last: dict[str, str] = {}      # the last writer call's pre-trim draft and its trimmed answer
    kept_call: dict = {}           # the token-limit record of the call whose answer is kept
    try:
        res = llm.generate(user, system=system, max_tokens=writer_tokens(llm))
    except LLMUnavailable as e:
        _log.error(f"Field '{field_name}': {e}")
        progress.warning(f"No model could write the '{field_name}' field (rate limit or quota)")
        return "Error: could not generate answer.", {"error": str(e)[:300]}
    def fit(text: str, call: str, chosen: Optional[tuple[str, list[str]]] = None, *, res: LLMResult) -> str:
        fitted, dropped = chosen or trim_to_length(field_name, text, plan, spec)
        # `trimmed_text`: what the cap cut from the answer that is kept (the last call's), so fact_loss
        # can tell "dropped by the cap" from "never written". `trimmed_sentences` counts every call's.
        # `drafts`: every writer call's answer before the cap (FYP-126), in call order; `truncated` marks
        # one the model stopped at its token limit.
        info.pop("trimmed_text", None)
        if dropped:
            info["trimmed_sentences"] = info.get("trimmed_sentences", 0) + len(dropped)
            info["trimmed_text"] = " ".join(dropped)
        info.setdefault("drafts", []).append({"call": call, "text": text, "trimmed_sentences": len(dropped),
                                              **({"combined": True} if chosen else {}),
                                              **({"truncated": True} if res.truncated else {})})
        last.update(draft=text, fitted=fitted)
        kept_call.clear()
        kept_call.update(length_record(res, call) or {})
        return fitted

    known = set(_EV_BLOCK.findall(evidence))    # the ids a "(E3)" may stand for
    answer = fit(_normalise_citations(res.text, known), "initial", res=res)
    info["model"] = res.model
    if opens_with_refusal(answer):
        answer = _refusal_repair(field_name, user, system, llm, evidence, known, answer, plan, fit, info, reserve,
                                 spec)

    def corrected(res: LLMResult, call: str, previous: str, flagged: Sequence[str]) -> Optional[str]:
        """A repair call's answer, fitted and recorded, or None when it may not replace `previous`: it
        is empty, or it has more numbers the evidence lacks than the answer it was asked to repair.
        Sentences it added (`drop_added_sentences`; `flagged`: the numbers it was asked to correct) are
        taken out first. What is left wrong in the answer that is kept is still removed or marked below."""
        text, added = drop_added_sentences(previous, _normalise_citations(res.text, known), flagged)
        if added:
            _log.warning(f"   ⚠ '{field_name}': the {call} added {len(added)} sentence(s) — dropped")
            info.setdefault("repair_added", []).append({"call": call, "sentences": added})
        candidate, cut = trim_to_length(field_name, text, plan, spec)
        was, now = unsupported_numbers(previous, evidence), unsupported_numbers(candidate, evidence)
        if not candidate.strip() or len(now) > len(was):
            _log.warning(f"   ⚠ '{field_name}': the {call} made the answer worse — the previous answer is kept")
            info.setdefault("repair_rejected", []).append({"call": call, "unsupported": [was, now]})
            info["drafts"].append({"call": call, "text": text, "trimmed_sentences": len(cut), "accepted": False,
                                   **({"truncated": True} if res.truncated else {})})
            return None
        return fit(text, call, res=res)

    if plan and fact_rewrite:
        answer = _rewrite_to_fit(field_name, plan, user, system, llm, evidence, last["draft"], answer, fit, info,
                                 reserve, spec)
    shared_contract = field_contract(field_name).get("version") == "shared-190/1"
    repair_spent = shared_contract and "fact_rewrite" in info
    bad = unsupported_numbers(answer, evidence) if verify else []
    # A comparison word the numbers contradict rides on the same repair call (FYP-101): no extra call.
    contradictions = comparison_contradictions(answer, evidence) if verify else []
    if contradictions:
        info["comparison_check"] = {"contradictions": contradictions}
    if (bad or contradictions) and not repair_spent:
        repair_spent = shared_contract
        problems = []
        if bad:
            _log.warning(f"   ⚠ '{field_name}': numbers not in evidence {bad} — repairing")
            progress.warning(f"{field_name}: {len(bad)} number(s) not found in the evidence, rewriting the answer")
            problems.append(f"These numbers in it do not appear in the evidence: {', '.join(bad)}. Copy every "
                            f"number from the evidence; drop any claim you cannot support.")
        if contradictions:
            _log.warning(f"   ⚠ '{field_name}': {len(contradictions)} comparison(s) contradict the numbers — repairing")
            progress.warning(f"{field_name}: {len(contradictions)} comparison word(s) contradict the numbers, rewriting")
            problems.append("These comparisons contradict the numbers they join:\n"
                            + "\n".join(f"- In \"{c['sentence'][:200]}\": {c['correct']}" for c in contradictions)
                            + "\nReword each one to match the values and the metric's direction; never call two "
                              "different values comparable.")
        try:
            res2 = llm.generate(
                user + f"\n\nYOUR PREVIOUS ANSWER:\n{answer}\n\n" + "\n".join(problems)
                + "\nRewrite the answer accordingly: change only what is listed above and do not add other "
                  "facts or numbers. Keep the [E#]/[G#] citations.",
                system=system, max_tokens=writer_tokens(llm), keep=reserve)
            fixed = corrected(res2, "number_repair", answer, bad)
            if fixed is not None:
                answer, info["repaired"] = fixed, True
                bad = unsupported_numbers(answer, evidence)
        except LLMUnavailable as e:
            _skipped(info, "number_repair", e)
            _log.error(f"Repair for '{field_name}' failed: {e}")
    info["unsupported"] = bad
    if verify and checker is not None:
        check_failures: list[str] = []
        name_nums: list[dict] = []
        mism, n_checked = row_check(answer, evidence, checker, check_failures, name_nums)
        info["row_check"] = {"numbers_checked": n_checked, "mismatches": mism}
        if name_nums:
            info["row_check"]["name_numbers"] = name_nums
        if mism and not repair_spent:
            _log.warning(f"   ⚠ '{field_name}': {len(mism)} number(s) attached to the wrong row/metric — repairing")
            progress.warning(f"{field_name}: {len(mism)} number(s) attached to the wrong table row, rewriting")
            fixes = "\n".join(f"- In \"{m['sentence'][:200]}\": {m['correct'] or m['number'] + ' belongs to another row'}"
                              for m in mism)
            try:
                res3 = llm.generate(
                    user + f"\n\nYOUR PREVIOUS ANSWER:\n{answer}\n\nSome numbers in it are attached to the wrong "
                           f"table row or metric:\n{fixes}\nRewrite the answer so that every number is attributed to "
                           f"its own row (model, mode, setting, dataset) and column (metric), as in the evidence; "
                           f"drop a claim rather than guess. Keep everything else and the [E#]/[G#] citations.",
                    system=system, max_tokens=writer_tokens(llm), keep=reserve)
                fixed = corrected(res3, "row_repair", answer, [*info["unsupported"], *(m["number"] for m in mism)])
                if fixed is not None:
                    answer, info["row_repaired"] = fixed, True
                    info["unsupported"] = unsupported_numbers(answer, evidence)
                    mism2, _ = row_check(answer, evidence, checker, check_failures, name_nums)
                    info["row_check"]["after_repair"] = mism2
            except LLMUnavailable as e:
                _skipped(info, "row_repair", e)
                _log.error(f"Row repair for '{field_name}' failed: {e}")
        if check_failures:   # the LLM part of the row check never ran: not a verified answer
            info["row_check"]["checker_failed"] = check_failures
    if contract_version() in PLAN_CONTRACTS:
        # After every writer call (a repair can write one back): the sentences that only say what the excerpts
        # lack leave the answer and stay in the debug record.
        answer, absent = drop_absence_sentences(answer)
        if absent:
            info["absence_removed"] = absent
    answer, capped = cap_citations(answer, evidence)
    if capped:
        info["citations_capped"] = capped
    if verify:
        # FYP-129: the final answer (after every repair, the length cap and the citation cap) is checked
        # again; a comparison still contradicted is taken out, its facts kept, and recorded.
        survived = comparison_contradictions(answer, evidence)
        removed: list[dict] = []
        if survived:
            answer, removed = remove_contradicted(answer, evidence)
            _log.warning(f"   ⚠ '{field_name}': {len(removed)} contradicted comparison(s) removed")
        claims = comparison_report(answer, evidence)
        if contradictions or survived or claims:
            cc = info.setdefault("comparison_check", {"contradictions": []})
            cc.update(after_repair=survived, removed=removed,
                      verified=sum(c["verdict"] == "verified" for c in claims),
                      unresolved=[{k: c[k] for k in ("sentence", "word", "subject", "targets", "reason")}
                                  for c in claims if c["verdict"] == "unresolved"])
    if plan:
        info["fact_plan"] = [f.as_dict() for f in plan]
        info["fact_coverage"] = coverage_report(plan, _answer_sentences(last["draft"]),
                                                _answer_sentences(last["fitted"]), _answer_sentences(answer))
    if verify:
        # What survived its repair is kept, visibly marked, and described for the diagnosis in main().
        rc = info.get("row_check", {})
        left = comparison_contradictions(answer, evidence)   # [] unless a removal could not take it out
        if left:
            info["comparison_check"]["left"] = left
        answer, kept = mark_unverified(answer, info["unsupported"], rc.get("after_repair", rc.get("mismatches", [])),
                                       comparisons=left)
        info["unsupported_kept"] = kept
        if kept:
            _log.warning(f"   ⚠ '{field_name}': {len(kept)} number(s) still unverified after repair, marked")
            progress.warning(f"{field_name}: {len(kept)} number(s) could not be verified and are marked")
    if kept_call:
        info["truncation"] = kept_call
        if kept_call["truncated"]:
            _log.warning(f"   ⚠ '{field_name}': the answer was cut off at the token limit ({kept_call['model']})")
            progress.warning(f"{field_name}: the model's answer was cut off at its token limit; the field may be incomplete")
    info["citations"] = sorted(_cited(answer))
    stray = residual_markers(_CITE.sub("", answer))
    if stray:     # a form `_normalise_citations` does not know: it would reach the reader
        info["residual_markers"] = stray
        _log.warning(f"   ⚠ '{field_name}': citation-like markers left in the answer: {stray}")
        progress.warning(f"{field_name}: {len(stray)} stray citation marker(s) left in the answer")
    info["contract"] = contract_record(field_name, answer, spec)
    return answer, info


def synthesize(field_answers: dict[str, str], llm: LLM, kept: Optional[list] = None,
               verify: bool = True, truncation: Optional[dict] = None, review: bool = False) -> str:
    """The At a Glance block. A number not found in the field answers gets UNVERIFIED_MARK; `kept`,
    when given, is extended with what was marked (`mark_unverified`'s entries). `truncation`, when
    given, gets the call's `length_record` if it hit the token limit."""
    user = ("Generate the At a Glance summary for this paper based on these field answers.\n\n"
            + json.dumps(field_answers, indent=2))
    try:
        system = f"{SYNTHESIS_SYSTEM}\n{paper_kind.REVIEW_SYNTHESIS_RULES}" if review else SYNTHESIS_SYSTEM
        res = llm.generate(user, system=system, max_tokens=SYNTH_MAX_TOKENS)
    except LLMUnavailable as e:
        _log.error(f"Synthesis failed: {e}")
        return "Error: synthesis failed."
    rec = length_record(res, "synthesis")
    if rec and truncation is not None:
        truncation.update(rec)
    if res.truncated:
        _log.warning(f"   ⚠ synthesis cut off at the token limit ({res.model})")
        progress.warning("At a Glance: the model's answer was cut off at its token limit; the block may be incomplete")
    out = res.text.strip()
    bad = unsupported_numbers(out, json.dumps(field_answers, ensure_ascii=False))   # "1\u202f853" stays one number
    if bad:
        _log.warning(f"   ⚠ synthesis numbers not in field answers: {bad}")
        if verify and out:
            out, entries = mark_unverified(out, bad, [], by_line=True)
            if kept is not None:
                kept.extend(entries)
    return out or "Error: synthesis returned empty."


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def tag_conflict_evidence(conflicts: list[dict], ids: dict[str, str | list[str]]) -> list[dict]:
    """Add the evidence label (`eid`, or None when that chunk is not in this field's evidence) to the
    figure (or text) and table sides of each conflict record, for `field_contexts[f]["evidence_conflicts"]`."""
    label = {v: k for k, v in ids.items() if isinstance(v, str)}
    for c in conflicts:
        side = c.get("figure") or c["text"]   # a chart value, or a sentence of the text (`reconcile_texts`)
        side["eid"] = label.get(side["id"])
        for t in c["tables"]:
            t["eid"] = label.get(t["id"])
    return conflicts


def figure_context(figs: list[dict]) -> dict:
    """The debug file's figure entries. `figures` holds each figure's full text, exactly the string
    `build_evidence` put in the prompt (the RAGAS judge reads it as context, so it must not be cut);
    `figure_refs` says which chunk each one is."""
    return {"figures": [f["text"] for f in figs],
            "figure_refs": [{"id": f["id"], "page": f.get("page", ""), "section": f.get("section", ""),
                             "type": f.get("type", "")} for f in figs]}


def main() -> None:
    ap = argparse.ArgumentParser(description="GraphRAG paper summarizer (v2)")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--retrieval", choices=RETRIEVAL_LEVELS, default="full",
                    help="ablation level (RETRIEVAL_LEVELS): below full, no graph facts and no graph hops; "
                         "unlike --no-graph, the primary model is still detected, so prompts stay the same")
    ap.add_argument("--saved-graph", type=Path, help="read an immutable graph snapshot; never activate or change Neo4j")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--no-text-conflicts", action="store_true",
                    help="keep a sentence's number even when a table states the same result differently")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--no-verify", action="store_true", help="skip the number, table-row and comparison checks, their repairs and the unverified marks")
    ap.add_argument("--no-row-check", action="store_true",
                    help="skip the check that each number is attributed to its own table row/column")
    ap.add_argument("--no-fact-plan", action="store_true",
                    help="no FACT PLAN in the training / architecture prompts and no fact coverage (FYP-131)")
    ap.add_argument("--no-fact-rewrite", action="store_true",
                    help="diagnose fact gaps without the single bounded recovery rewrite (FYP-167)")
    ap.add_argument("--field", default=None)
    ap.add_argument("--no-synth", action="store_true")
    ap.add_argument("--keep-citations", action="store_true", help="keep [E#]/[G#] markers in the output")
    ap.add_argument("--strict-complete", action="store_true",
                    help="exit non-zero if any field or synthesis fails to generate (e.g. quota exhausted)")
    ap.add_argument("--output", default=str(OUTPUT_PATH))
    ap.add_argument("--debug-output", default=str(DEBUG_PATH))
    args = ap.parse_args()
    claims_version()   # a bad V2_FACT_CLAIMS fails here, before any writer call

    schema = SUMMARY_SCHEMA
    if args.field:
        if args.field not in schema:
            raise SystemExit(f"Unknown field '{args.field}'. Choose from {list(schema)}")
        schema = {args.field: schema[args.field]}

    llm = LLM("summarize")
    policy = evidence_policy(getattr(llm, "chain", []))
    if policy.name != "legacy":   # every writer attempt is checked against the same allocation
        llm.prompt_check = policy.check
    driver = None
    graph = json.loads(args.saved_graph.read_text()) if args.saved_graph else None
    if graph is None:
        from neo4j import GraphDatabase
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        driver.verify_connectivity()
    t0 = time.time()

    progress.step("Loading chunks and embeddings from the graph")
    corpus = corpus_from_graph(graph) if graph is not None else load_corpus(driver)
    if not corpus.chunks:
        raise SystemExit("❌ No chunks in Neo4j — build the graph first (kg_v2.py).")
    progress.step("Loading the embedding and reranker models")
    models = Models(use_rerank=not args.no_rerank)
    prepare_dense(corpus, models)
    kind = paper_kind.resolve(os.getenv("PAPER_KIND", ""),
                              paper_kind.detect(corpus.title, paper_kind.front_matter(corpus.chunks)))
    if kind.review:
        _log.info(f"📖 Literature review ({kind.review_cues[:3]}): no main system, review-shaped questions, "
                  f"results attributed to the cited studies")
    proposed = ""
    if args.no_graph or kind.review:
        primary = ""
        if args.no_graph:
            corpus.mentions, corpus.relations = [], []
    elif graph is not None:
        primary, proposed = snapshot_primary(graph, corpus)
    else:
        primary = detect_primary(driver, corpus)
        proposed = detect_proposed(driver, corpus)
        if policy.expansion_cap:
            load_passage_graph(driver, corpus)
    index = number_index(corpus.chunks)       # for the diagnosis of unverified numbers
    table_facts = build_table_index(c for c in corpus.chunks if c.type == "table")   # FYP-40
    text_tables = [] if args.no_text_conflicts else table_contexts(c for c in corpus.chunks if c.type == "table")
    checker = None if (args.no_verify or args.no_row_check) else LLM("check")

    def field_facts(name: str) -> list[GraphFact]:
        return ([] if args.no_graph or args.retrieval != "full"
                else snapshot_graph_facts(name, graph, primary) if graph is not None
                else graph_facts(name, driver, primary))

    def warm(name: str, question: str) -> None:
        """Rerank the field's candidates before its inventory facts are known: those only add their own source
        passages (`required`), so `gather` later finds every other score in `models.cache`. Nothing else is kept."""
        try:
            sources = list(dict.fromkeys(cid for f in field_facts(name) for cid in f.chunks))
            retrieve(name, question, corpus, models, policy=policy, sources=sources, level=args.retrieval)
            if not args.no_figures:
                retrieve_figures(name, question, corpus, models)
        except Exception as e:      # gather repeats the same work and reports a real failure there
            _log.warning(f"   early reranking for '{name}' failed ({str(e)[:120]}); it runs with the field")

    # Retrieval (CPU: reranker) runs in a background thread while this one waits on the LLM; torch releases
    # the GIL, so the two overlap. Under plan/2 every field's evidence is gathered before any writer call, so
    # the overlap that is left is with the fact-list calls below: the fields' candidates are reranked meanwhile.
    pool = ThreadPoolExecutor(max_workers=1)
    listing_facts = fact_inventory.enabled() and not args.no_fact_plan
    if listing_facts and models.reranker is not None and getattr(models, "cache", None) and args.retrieval != "dense":
        for name, q in schema.items():
            pool.submit(warm, name, q)

    # The paper-wide fact list (opt-in, docs/design/fact_inventory.md): one pass before any field, because
    # retrieval admits the passages each field's facts come from.
    inventory: Optional[dict] = None
    if listing_facts:
        _log.info("\n🧾 Listing the paper's facts…")
        # keep: every planned writer call (the fields and the synthesis) still has its attempt after this pass;
        # prompt_tokens: each extraction call fits the allocation the writer calls are checked against.
        inventory = fact_inventory.extract(corpus_debug(corpus), llm, SUMMARY_SCHEMA, title=corpus.title,
                                           unsupported=unsupported_numbers,
                                           keep=len(schema) + (0 if args.no_synth or args.field else 1),
                                           prompt_tokens=policy.total_tokens if policy.name != "legacy" else 0)
    inventory_facts = inventory["facts"] if inventory else []

    figure_traces: dict[str, list[dict]] = {}
    expansion_traces: dict[str, list[dict]] = {}

    def gather(name: str, question: str) -> tuple[list[dict], list[dict], list[GraphFact], list[dict]]:
        trace: list[dict] = []
        figure_trace = figure_traces[name] = []
        expansion_trace = expansion_traces[name] = []
        facts = field_facts(name)
        sources = list(dict.fromkeys(cid for f in facts for cid in f.chunks))
        return (retrieve(name, question, corpus, models, trace, policy=policy, sources=sources,
                         expansion_trace=expansion_trace, level=args.retrieval,
                         required=fact_inventory.sources(inventory_facts, name)),
                [] if args.no_figures else retrieve_figures(name, question, corpus, models, trace=figure_trace,
                                                            required=fact_inventory.sources(inventory_facts, name)),
                facts,
                trace)

    field_answers: dict[str, str] = {}
    field_contexts: dict[str, dict] = {}
    word_budget = summary_word_budget()
    pending = {name: pool.submit(gather, name, q) for name, q in schema.items()}
    def prepare(name: str, question: str) -> dict:
        """A field's evidence, ready for the writer: retrieval, conflict checks, graph facts, packing."""
        _log.info(f"\n📋 Field: {name}")
        chunks, figs, facts, candidates = pending[name].result()
        _log.info(f"   evidence: {len(chunks)} chunks, {len(figs)} figures, {len(facts)} graph facts in the pool")
        # A chart value that disagrees with the same cell of a parsed table is resolved before the writer
        # sees it (docs/design/evidence_conflicts.md); no model call.
        figs, conflicts = reconcile_figures(figs, table_facts)
        graph_dropped: list[dict] = []    # FYP-132: the pool facts left out, and why
        facts = select_graph_facts(name, facts, chunks, figs, candidates, graph_dropped, policy=policy)
        allocation: dict = {}
        if policy.name != "legacy":
            chunks, figs, facts, allocation = budget_field(name, question, corpus.title, primary,
                                                          chunks, figs, facts, policy, proposed=proposed,
                                                          inventory=inventory_facts)
            excluded = {c["id"] for c in allocation["excluded"] if c["kind"] == "chunk"}
            for candidate in candidates:
                if candidate["id"] in excluded:
                    candidate["status"] = "rendered_prompt_budget"
        _log.info(f"   graph facts kept: {len(facts)} of {len(facts) + len(graph_dropped)}")
        # A sentence that states a table cell's result (same row, column and conditions) with another number
        # gets the table value instead: the table is primary (docs/design/evidence_conflicts.md).
        chunks, text_conflicts = reconcile_texts(chunks, text_tables, (primary, proposed))
        conflicts += text_conflicts
        evidence, ids = build_evidence(chunks, figs, facts)
        conflicts = tag_conflict_evidence(conflicts, ids)
        return {"chunks": chunks, "figs": figs, "facts": facts, "candidates": candidates,
                "graph_dropped": graph_dropped, "allocation": allocation, "conflicts": conflicts,
                "evidence": evidence, "ids": ids}

    prepared: dict[str, dict] = {}
    sizing: dict = {}
    field_claimed: dict[str, frozenset[str]] = {}
    if contract_version() == "plan/2":
        # FYP-207: the budget is split by fact load before any field is written, so every field's evidence is
        # gathered first; under plan/2 retrieval no longer overlaps the writer calls.
        for n, (name, question) in enumerate(schema.items()):
            progress.step(f"Gathering the summary evidence: {name}", n + 1, len(schema))
            prepared[name] = prepare(name, question)
        if not args.no_fact_plan and inventory_facts and len(prepared) > 1:
            caps = {name: (PLAN_MAX_REQUIRED if name in FIELD_CONTRACTS else STATEMENT_MAX_REQUIRED)
                    for name in prepared}
            field_claimed = fact_inventory.allocate_claimed(
                {name: (p["evidence"], p["ids"]) for name, p in prepared.items()},
                inventory_facts,
                caps,
                NUMERIC_FIELDS,
            )
        loads = {}
        for name, question in schema.items():
            p = prepared[name]
            plan = field_prompt(name, question, corpus.title, primary, p["evidence"], not args.no_fact_plan,
                                proposed=proposed, inventory=inventory_facts, ids=p["ids"],
                                claimed=field_claimed.get(name))[2]
            loads[name] = fact_load(plan, evidence_checklist(name, p["evidence"], primary))
        sizing = load_sizing(loads, word_budget)
        _log.info(f"   plan/2 field sizes: {sizing['sizes']}")
    write_order = plan_write_order(schema, sizing["loads"]) if sizing else list(schema.items())
    for n, (name, question) in enumerate(write_order):
        progress.step(f"Writing the summary: {name}", n + 1, len(schema))
        p = prepared.pop(name) if name in prepared else prepare(name, question)
        chunks, figs, facts, candidates = p["chunks"], p["figs"], p["facts"], p["candidates"]
        graph_dropped, allocation, conflicts = p["graph_dropped"], p["allocation"], p["conflicts"]
        evidence, ids = p["evidence"], p["ids"]
        # planned writer calls after this field: the later fields and the synthesis (FYP-176)
        reserve = len(write_order) - n - 1 + (0 if args.no_synth or args.field else 1)
        room = summary_room(word_budget, name, field_answers, sizing.get("sizes"))
        answer, info = answer_field(name, question, corpus.title, primary, evidence, llm,
                                    verify=not args.no_verify, checker=checker, fact_plan=not args.no_fact_plan,
                                    fact_rewrite=not args.no_fact_rewrite, reserve=reserve, proposed=proposed,
                                    inventory=inventory_facts, ids=ids, budget_left=room,
                                    words=field_words(sizing["sizes"][name], room) if sizing else None,
                                    claimed=field_claimed.get(name), review=kind.review)
        info["figure_candidates"] = figure_traces[name]
        info["evidence_policy"] = allocation or {"name": policy.name, "models": policy.models,
                                                 "max_chunks": policy.max_chunks, "version": policy.version}
        info["passage_expansion"] = [
            {**p, "packing_status": next((c["status"] for c in candidates if c["id"] == p["id"]), p["reason"])}
            for p in expansion_traces[name]]
        if "unsupported_kept" in info:
            info["unsupported_kept"] = diagnose_unsupported(info["unsupported_kept"], index, candidates)
        field_answers[name] = answer if args.keep_citations else _CITE.sub("", answer).strip()
        # The graph facts' source chunks, shaped like `chunks`, so the UI can label them by page.
        graph_chunks = [{"id": c.id, "section": c.section, "page": c.page_label, "type": c.type}
                        for c in (corpus.by_id.get(cid) for cid in
                                  dict.fromkeys(x for f in facts for x in getattr(f, "chunks", ())))
                        if c is not None]
        field_contexts[name] = {"chunks": chunks, "graph": facts, "graph_chunks": graph_chunks,
                                "graph_dropped": graph_dropped,
                                **figure_context(figs), "candidates": candidates, "evidence_ids": ids,
                                "evidence_conflicts": conflicts, "answer_with_citations": answer, **info}
        mark = "⚠ cut off:" if info.get("truncation", {}).get("truncated") else "✅"
        _log.info(f"   {mark} {field_answers[name][:140]}…")

    field_answers = {k: field_answers[k] for k in schema if k in field_answers}
    field_contexts = {k: field_contexts[k] for k in schema if k in field_contexts}

    pool.shutdown()
    synth_kept: list[dict] = []
    synth_truncation: dict = {}
    if args.no_synth or args.field:
        output = "# Paper Summary — Field Answers\n\n" + "".join(
            f"## {k.capitalize()}\n{v}\n\n" for k, v in field_answers.items())
    else:
        _log.info("\n🔄 Synthesizing…")
        progress.step("Writing the at-a-glance synthesis")
        synthesis = synthesize(field_answers, llm, synth_kept, verify=not args.no_verify,
                               truncation=synth_truncation, **({"review": True} if kind.review else {}))
        output = ("# Paper Summary\n\n## At a Glance\n\n" + synthesis + "\n\n---\n\n"
                  "## Field-by-Field Breakdown\n\n"
                  + "".join(f"### {k.capitalize()}\n{v}\n\n" for k, v in field_answers.items()))

    # The synthesis has no retrieval of its own: judge its numbers against every field's candidates
    # (chosen anywhere wins), since they should have come from some field's answer.
    merged: dict[str, str] = {}
    for ctx in field_contexts.values():
        for c in ctx["candidates"]:
            if merged.get(c["id"]) != "chosen":
                merged[c["id"]] = c["status"]
    synth_kept = diagnose_unsupported(synth_kept, index, [{"id": i, "status": st} for i, st in merged.items()])
    kept_by_field = {name: ctx["unsupported_kept"] for name, ctx in field_contexts.items()
                     if ctx.get("unsupported_kept")}
    if synth_kept:
        kept_by_field["synthesis"] = synth_kept

    for path in (args.output, args.debug_output):
        Path(path).parent.mkdir(parents=True, exist_ok=True)   # e.g. CI's eval_results/
    Path(args.output).write_text(output, encoding="utf-8")
    Path(args.debug_output).write_text(json.dumps({
        "title": corpus.title, "primary_model": primary, "proposed_method": proposed or None,
        "paper_kind": {"kind": kind.kind, "review_cues": kind.review_cues, "method_cues": kind.method_cues,
                       "title_cue": kind.title_cue},
        "retrieval_level": args.retrieval,
        "field_answers": field_answers,
        "field_contexts": field_contexts, "synthesis_unsupported_kept": synth_kept,
        # Always written, so the processing review can tell "checked, none cut off" from an older run.
        "synthesis_truncation": synth_truncation or None,
        "unsupported_summary": unsupported_summary(kept_by_field),
        "corpus_chunks": corpus_debug(corpus), "llm_usage": llm.usage,
        "request_attempts": attempt_report(),
        "writer_execution": llm.execution_report() if hasattr(llm, "execution_report") else {},
        "checker_usage": checker.usage if checker is not None else {},
        "summary_contract": contract_version(),
        "fact_claims": claims_version() if fact_claims_on() else "off",   # FYP-203: "claims/1" (fact-plan/5)
        "field_sizing": sizing or None,
        "fact_inventory": fact_inventory.record(inventory) if inventory else None,
        "completion": {"state": "incomplete" if any(
            c.get("error") or c.get("truncation", {}).get("truncated")
            or (os.getenv("V2_SUMMARY_CONTRACT") == "shared-190/1"
                and (not c.get("contract", {}).get("valid") or c.get("row_check", {}).get("checker_failed")))
            for c in field_contexts.values()) or synth_truncation.get("truncated")
            or (not args.no_synth and not args.field and synthesis.startswith("Error:")) else "complete"},
        "seconds": round(time.time() - t0, 1),
        # A rerun that read its reranker scores from the cache did not exercise the reranker (docs/agents/retrieval.md).
        "model_cache": ({"mode": models.cache.mode, **models.cache.stats} if getattr(models, "cache", None) else None),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    if driver is not None:
        driver.close()
    print(f"\n✅ Summary → {args.output}   (debug → {args.debug_output})")
    print(llm.usage_report())
    if getattr(models, "cache", None):
        print(models.cache.report())
    failed = [name for name, ctx in field_contexts.items()
              if ctx.get("error") or field_answers.get(name, "").startswith("Error:")]
    if not args.no_synth and not args.field and synthesis.startswith("Error:"):
        failed.append("synthesis")
    if args.strict_complete and failed:
        raise SystemExit(f"❌ Incomplete summary (--strict-complete): failed fields: {', '.join(failed)}")


if __name__ == "__main__":
    sys.exit(main())
