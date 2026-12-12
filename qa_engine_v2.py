"""
qa_engine_v2.py — /api/chat v2: GraphRAG question answering over the kg_v2 graph.

v1 (qa_engine.py) is untouched; this file is a side-by-side alternative.
See decisions.md §8. Summary of what changed:

  Models     every LLM call goes through llm_client.LLM("chat")
             (gpt-oss-120b → qwen3.8-27b → gemini-3.5-flash-lite) instead of the
             retired Llama 4 Scout hard-coded twice.
  Calls      entity extraction and the HyDE paragraph are one structured call
             (v1 made two), so a question costs 3 LLM calls, not 4, against an
             8K TPM budget. Verification uses a Pydantic schema, not a regex over
             free text.
  Retrieval  HyDE and raw-query vector hits are pooled before reranking, instead
             of HyDE first and a raw-query retry only below a score threshold.
             A failed HyDE call degrades to the raw query rather than crashing.
  Graph      entities also match on kg_v2 aliases ("MoE" ↔ "Mixture-of-Experts");
             edges keep their real direction and SCORED_ON edges show
             value / dataset / setting (v1 printed only the relation type).
  Citations  chunks are labelled [C1]..[Cn] in the prompt; gpt-oss's 【C1】 markers
             are normalised, then rewritten to v1's [Ref: chunk_XXXXX] format, so
             evaluate_system.py counts them the same way. Every cited chunk of a
             sentence is checked, not only the first.

Usage
    python qa_engine_v2.py "What datasets is the model evaluated on?"   # answer on stdout
    python qa_engine_v2.py "..." --json                                 # answer + verification + metadata
    python qa_engine_v2.py --serve                                      # server.js worker (JSON lines)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, Optional

from dotenv import load_dotenv
from neo4j import GraphDatabase
from pydantic import BaseModel, model_validator

from doc_utils import rerank_passage, result_quantities_in_text, parse_result_quantity
from kg_v2 import split_sentences
from summarize_v2 import BM25, GraphFact, number_provenance, length_record
from llm_client import LLM, LLMUnavailable, LLMResult, _profile_for
from qa_routes import QUESTION_TYPES, ResultFact, anchored_parts, question_tables, route_question, validate_computed_fact
from qa_repair import repair_answer
from qa_config import QAConfig
from qa_conversation import validate_conversation
from results_core import row_from_edge, table_values, value_conflict
from results_lookup import result_vocabulary, results_lookup, unasked_variants
from settings import neo4j_settings
import model_cache

load_dotenv()
# stdout carries the answer for server.js, so all logging goes to stderr
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s", stream=sys.stderr)
_log = logging.getLogger("qa_engine_v2")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD = neo4j_settings()   # settings.py: same env vars and defaults

EMBEDDING_MODEL = "BAAI/bge-m3"          # 1024-d, must match kg_v2's chunk_embeddings index
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
SUMMARY_PATH = Path(os.getenv("QA_SUMMARY_PATH", "paper_summary.md"))   # the server writes it here

TOP_K_FETCH = 20          # candidates per vector search (HyDE and raw query)
RERANK_POOL = 24          # pooled candidates sent to the cross-encoder (~1 s each on CPU)
RERANK_MAX_LENGTH = 512
TOP_K_FINAL = 6           # kept after reranking; kg_v2 chunks are packed paragraphs (~1.2K chars)
MAX_SUB_QUESTIONS = 3     # parts of a multi-part question that each get a chunk of their own
SUB_QUESTION_FETCH = 8    # vector hits per part
SUB_QUESTION_RERANK = 4   # of those, cross-encoded against the part (~0.75 s each on CPU)
SUB_QUESTION_LEXICAL = 3  # BM25 hits per part over the paper's chunks, cross-encoded too when new
PART_MIN_SCORE = 0.5      # a part's passage below its best joins only at this cross-encoder score or above
MAX_NAMED_TABLES = 2      # tables a question names whose passages join the context
NAMED_TABLE_CHUNKS = 2    # passages per named table (a long table is several chunks)
MAX_CHUNK_CHARS = 2000
MAX_SUMMARY_CHARS = 1500
MAX_TRIPLES = 20
MAX_CLAIMS = 8            # cited sentences per verifier call
MAX_VERIFY_CALLS = 2      # claims past MAX_CLAIMS × MAX_VERIFY_CALLS are reported as unchecked
MIN_UNCITED_WORDS = 5     # a shorter uncited sentence ("In short, yes.") is not counted as a claim
VERIFY_SOURCE_CHARS = 900   # per cited chunk, chosen by claim_excerpt
MAX_FACT_SOURCE_CHUNKS = 2  # source chunks of a cited graph fact shown to the verifier

ANSWER_MAX_TOKENS = 1500  # gpt-oss reasoning tokens count toward this
PLAN_MAX_TOKENS = 800    # entities + HyDE + question type and slots
VERIFY_MAX_TOKENS = 800


# ─────────────────────────────────────────────
# STRUCTURED OUTPUTS
# ─────────────────────────────────────────────
SLOT_FIELDS = ("models", "metrics", "datasets", "settings")


class AblationPair(BaseModel):
    full: str      # the complete configuration, as the paper names it ("FooNet")
    ablated: str   # the variant with a component removed or changed ("FooNet w/o MoE")


# One plan call: graph seeds, the HyDE paragraph, and the routing fields (qa_routes).
# (Comments, not a docstring: a docstring would be sent to the model as the schema's description.)
# The routing fields have no schema defaults, which Gemini's response_schema may reject, but
# validation is lenient: a reply that lacks them, or has an unknown question_type, becomes a
# `factual` plan with empty slots, which takes today's path.
class QueryPlan(BaseModel):
    entities: list[str]
    hypothetical_answer: str
    standalone_question: str
    question_type: Literal["factual", "lookup", "comparison", "ablation", "other"]
    models: list[str]
    metrics: list[str]
    datasets: list[str]
    settings: list[str]
    ablation: AblationPair
    exclude: list[str]
    sub_questions: list[str]

    @model_validator(mode="before")
    @classmethod
    def _lenient_routing_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        data["standalone_question"] = str(data.get("standalone_question") or "")
        qtype = str(data.get("question_type") or "").strip().lower()
        data["question_type"] = qtype if qtype in QUESTION_TYPES else "factual"
        for key in (*SLOT_FIELDS, "exclude"):
            v = data.get(key)
            items = [v] if isinstance(v, str) else (v if isinstance(v, (list, tuple)) else [])
            data[key] = [str(x).strip() for x in items if isinstance(x, (str, int, float)) and str(x).strip()]
        ab = data.get("ablation")
        if isinstance(ab, (list, tuple)):
            ab = {"full": ab[0] if len(ab) > 0 else "", "ablated": ab[1] if len(ab) > 1 else ""}
        if isinstance(ab, dict):
            ab = {k: str(ab.get(k) or "").strip() for k in ("full", "ablated")}
        elif not isinstance(ab, AblationPair):
            ab = {"full": "", "ablated": ""}
        data["ablation"] = ab
        parts = data.get("sub_questions")
        parts = [parts] if isinstance(parts, str) else (parts if isinstance(parts, (list, tuple)) else [])
        data["sub_questions"] = list(dict.fromkeys(str(x).strip() for x in parts
                                                   if isinstance(x, str) and str(x).strip()))[:MAX_SUB_QUESTIONS]
        return data


class ClaimVerdict(BaseModel):
    id: int
    verdict: Literal["SUPPORTED", "UNSUPPORTED"]
    reason: str


class Verdicts(BaseModel):
    verdicts: list[ClaimVerdict]


PLAN_PROMPT = """You prepare retrieval for a question about one ML research paper.

1. entities: the ML/technical entities named in the question (models, methods,
   datasets, metrics, tasks), as written. Empty list if there are none.
2. hypothetical_answer: a concise technical paragraph (3-5 sentences) that would
   directly answer the question. Use precise technical language. Do not say you
   don't know; write the most plausible answer based on common ML/CV conventions.
3. question_type, one of:
   - "lookup": asks for a reported score or number ("What BLEU does X get on WMT14?");
   - "comparison": asks which model, mode or setting scores best, how several compare, or
     how much one scores above or below another ("How much higher is X than Y on Z?");
   - "ablation": asks what removing, adding or changing one component does to a score;
   - "factual": any other question about the paper (method, data, claims, limitations);
   - "other": not about the paper.
4. models, metrics, datasets, settings: the names the question uses for each, as the
   paper's results tables would most likely print them (a model, method or variant; a
   metric; a benchmark or dataset; a condition such as "5-shot" or "100 tokens"). Keep a
   numeric limit with its words and unit, as one item ("under 100 vision tokens",
   "at least 400 tokens"). Empty lists when the question names none.
5. ablation: for an ablation question, "full" is the complete configuration and "ablated"
   the variant without (or with a changed) component, as the paper would name them
   (e.g. "FooNet" and "FooNet w/o MoE"). Empty strings otherwise.
6. exclude: names or name parts of table rows the question rules out of a comparison
   ("single (non-ensemble) models" → ["Ensemble"]; "earlier work, not the authors'" → ["Ours"]).
   Empty list otherwise.
7. sub_questions: when the question asks for two or more separate things (a score and a
   training detail, a model and its hyper-parameters, a number and a reason), one short,
   self-contained search question per thing, naming the model, dataset or table the question
   identifies (at most 3). When a part asks about something another part identifies ("which
   harness scored 53.7, and what timeout does it use?"), never guess its name: name it only if
   the question or the names the paper's tables print make it certain, otherwise ask about the property itself ("Which
   harness hardcodes a command timeout, and how long is it?"). Empty list when it asks for one
   thing.

Question: {query}"""

ANSWER_SYSTEM = """You are a research assistant answering questions about a technical paper.
Use the provided SUMMARY, KNOWLEDGE GRAPH, and PAPER CHUNKS to answer the user's question.

RULES:
1. Be technically precise, professional, and CONCISE.
2. SYNTHESIZE information from all context sources into a single, coherent narrative.
3. AVOID REPETITION. Do not state the same fact or disclaimer in multiple paragraphs.
4. If a specific table is not present but a text description or figure caption provides the relevant data, use that information.
5. If the answer is truly not in the context, say so once.
6. Cite the chunks and graph facts you use with their labels in square brackets, e.g. [C2], [G3] or [C1][G4],
   placed before the sentence's final period. Every sentence that states something about the paper needs one;
   the PAPER SUMMARY has no labels, so cite the chunk or graph fact that supports the statement.
7. Copy numbers exactly as they appear in the context.
8. Report every conflicting observation and its sources; retain uncertainty and never choose a majority value."""

# Appended to ANSWER_SYSTEM only when a routed question found result rows, so the default
# path (and QA_ROUTING=0, variant A of the chat evaluation) keeps today's prompt.
RESULTS_RULES = """
9. RESULTS FROM THE TABLES lines [R1], [R2], ... were looked up in the paper's results tables by code.
   Prefer them for scores, cite them like the other labels (e.g. [R1]) and copy their values exactly.
10. Lines marked "(computed)" hold rankings and differences calculated by code from those rows.
   Use them as given: do not redo, round differently or change the arithmetic."""

VERIFY_PROMPT = """For each numbered claim below, decide if the SOURCE TEXT supports it.
A claim is SUPPORTED only if the source states it or directly implies it; numbers must match.
Conflicting source observations require explicit disclosure of the alternatives; a selected value alone is UNSUPPORTED.
Give a one-sentence reason for each verdict.

"""


def numeric_values(text: str) -> set[Decimal]:
    """Normalized numeric tokens for conservative derived-evidence guards."""
    return {value for q in result_quantities_in_text(text) for value in (q.mean, q.spread) if value is not None}


def computed_values(fact: ResultFact) -> set[Decimal]:
    """Only independently checked arithmetic outputs can extend primary numeric evidence."""
    out: set[Decimal] = set()
    listed = fact.data.get("differences")
    values = [fact.data.get(key) for key in ("absolute", "relative", "difference", "reverse_relative")]
    for raw in [*values, *(listed if isinstance(listed, list) else [])]:
        if isinstance(raw, (int, float, Decimal)) and not isinstance(raw, bool):
            value = Decimal(str(raw))
            if value.is_finite():
                out.update((value, value.copy_abs()))
    return out


def completion_record(result: LLMResult, producer: str) -> dict:
    """Completion of the retained call, independently of claim support."""
    reason = result.finish_reason or ""
    stopped = reason.lower().split(".")[-1] in ("stop", "end_turn", "eos_token")
    return {"complete": False if result.truncated else (True if stopped else None),
            "producer": producer, "model": result.model, "finish_reason": reason,
            "retried": result.length_retry, "truncated": result.truncated,
            "truncation": length_record(result, producer)}


# ─────────────────────────────────────────────
# CITATIONS
# ─────────────────────────────────────────────
_FULLWIDTH_CITE = re.compile(r"【\s*([CGR]?)(\d+)[^】]*】")
_CITE_GROUP = re.compile(r"\[\s*(?:Ref:\s*)?[CGR]\d+(?:\s*[,;]\s*(?:Ref:\s*)?[CGR]?\d+)*\s*\]")
_CITE_RUN = re.compile(r"(?:\s*\[\s*(?:Ref:\s*)?[CGR]\d+(?:\s*[,;]\s*(?:Ref:\s*)?[CGR]?\d+)*\s*\])+")


def normalise_citations(text: str) -> str:
    """gpt-oss emits OpenAI-style 【C1】 / 【C1†L3】 markers — map them to [C1] (or [G1], [R1])."""
    return _FULLWIDTH_CITE.sub(lambda m: f"[{m.group(1) or 'C'}{m.group(2)}]", text or "").strip()


def _labels_in(group: str) -> list[str]:
    """"[C1, 3]" → C1, C3 and "[G2, C4]" → G2, C4: a bare number takes the previous letter."""
    labels, kind = [], "C"
    for letter, n in re.findall(r"([CGR]?)(\d+)", group):
        kind = letter or kind
        labels.append(f"{kind}{n}")
    return labels


def answer_claims(answer: str) -> list[tuple[str, list[str]]]:
    """
    (sentence without citation markers, [labels it cites]) for every claim in the answer.
    Uncited sentences are claims too (labels == []) unless they are short, a heading or
    a lead-in ending in ":", so the verifier can report them as unchecked.
    """
    # "claim. [C1]" → "claim [C1]." so the marker stays with its sentence
    text = re.sub(r"([.!?])(" + _CITE_RUN.pattern + r")", r"\2\1", answer)
    out = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#"):
            continue
        for sent in split_sentences(line.lstrip("-*• ").strip()):
            labels = [lab for g in _CITE_GROUP.findall(sent) for lab in _labels_in(g)]
            claim = re.sub(r"\s+", " ", _CITE_GROUP.sub("", sent))
            claim = re.sub(r"\s+([.!?,;:])", r"\1", claim).strip()
            words = len(re.findall(r"\w+", claim))
            if labels and words < 3:
                continue        # a citation on its own line ("[C2]") is not a claim
            if not labels and (words < MIN_UNCITED_WORDS or claim.rstrip("*_ ").endswith(":")):
                continue
            out.append((claim, list(dict.fromkeys(labels))))
    return out


def cited_claims(answer: str) -> list[tuple[str, list[str]]]:
    """(sentence without citation markers, [labels it cites]) for every cited sentence."""
    return [(claim, labels) for claim, labels in answer_claims(answer) if labels]


def claim_excerpt(text: str, claim: str, limit: int = 900) -> str:
    """
    The part of a cited chunk the verifier sees. Cutting chunks at a fixed length hid
    the evidence: Table 2 of Attention Is All You Need is a 1560-char chunk with the
    28.4 / 41.8 BLEU row at the end, so a correct answer was flagged unsupported.
    Keep the first line (caption / heading) and the lines sharing the most numbers,
    then words, with the claim, in document order.
    """
    if len(text) <= limit:
        return text
    lines = [ln for ln in re.split(r"\n+|(?<=[.!?])\s+(?=[A-Z])", text) if ln.strip()]
    nums = set(re.findall(r"\d+(?:\.\d+)?", claim))
    words = {w for w in re.findall(r"[a-z][a-z0-9-]{2,}", claim.lower())}

    def score(ln: str) -> float:
        return (5 * len(nums & set(re.findall(r"\d+(?:\.\d+)?", ln)))
                + len(words & set(re.findall(r"[a-z][a-z0-9-]{2,}", ln.lower()))))

    keep, used = {0}, len(lines[0])
    for i in sorted(range(1, len(lines)), key=lambda i: -score(lines[i])):
        if score(lines[i]) <= 0 or used + len(lines[i]) > limit:
            continue
        keep.add(i)
        used += len(lines[i])
    return "\n".join(lines[i] for i in sorted(keep))[:limit]


def _ids_of(value: str | list[str] | tuple[str, ...]) -> list[str]:
    return [value] if isinstance(value, str) else list(value)


def render_citations(answer: str, label_to_id: dict[str, str | list[str]]) -> str:
    """
    [C2][C5] → [Ref: chunk_00012] [Ref: chunk_00031] (v1's format). A [G#] label maps to the
    chunks its graph edge was extracted from, an [R#] to the chunks of its result rows.
    Unknown labels, and facts without source chunks, are dropped.
    """
    def repl(m: re.Match) -> str:
        ids = [i for lab in _labels_in(m.group(0)) if lab in label_to_id for i in _ids_of(label_to_id[lab])]
        return (" " + " ".join(f"[Ref: {i}]" for i in dict.fromkeys(ids))) if ids else ""
    return _CITE_RUN.sub(repl, answer).strip()


# ─────────────────────────────────────────────
# QA ENGINE CLASS
# ─────────────────────────────────────────────
class QAEngine:
    """
    Hybrid GraphRAG QA engine with:
      - Cross-encoder reranking  (precision)
      - HyDE query expansion     (recall)
      - Faithfulness verification (trust)
    """

    _instance = None  # singleton

    def __init__(self):
        _log.info("Initializing QAEngine v2...")
        self.llm = LLM("chat")
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

        from sentence_transformers import SentenceTransformer
        local = Path(f"models/{EMBEDDING_MODEL.replace('/', '_')}")
        self.encoder = SentenceTransformer(str(local) if local.exists() else EMBEDDING_MODEL)
        self.reranker = None
        try:
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder(RERANKER_MODEL, max_length=RERANK_MAX_LENGTH, device="cpu")
        except Exception as e:
            _log.warning(f"Reranker unavailable ({str(e)[:120]}) — using vector scores only")
        self.cache = model_cache.ModelCache()     # reranker scores: a repeated question (the chat eval) reuses them
        self.reranker_id = model_cache.model_identity(RERANKER_MODEL, self.reranker)
        self._background = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qa-rerank")
        _log.info("QAEngine v2 initialized.")

    def close(self):
        """Clean up resources."""
        if self.driver:
            self.driver.close()

    @classmethod
    def get_instance(cls):
        """Lazy singleton — reuses models across calls."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def embed(self, text: str) -> list[float]:
        # kg_v2 stores normalised vectors
        return self.encoder.encode(text, normalize_embeddings=True).tolist()

    # ─────────────────────────────────────────────
    # STEP 1 — Query plan: entities + HyDE paragraph in one call
    # ─────────────────────────────────────────────
    def _results_vocabulary(self) -> dict[str, list[str]]:
        """The results tables' own names for the plan's slots (`result_vocabulary`), so a question's
        paraphrase ("the authors' deterministic classifier") becomes the printed row label ("Ours - det").
        Empty with routing off, no driver, no rows, or a Neo4j error: the plan is then made as before."""
        if not getattr(self, "_active_config", QAConfig()).results_routing or getattr(self, "driver", None) is None:
            return {}
        try:
            return result_vocabulary(self.driver)
        except Exception as e:  # Neo4j down or a schema surprise: plan without the names
            _log.warning(f"   results vocabulary failed ({str(e)[:160]}); plan without it")
            return {}

    @staticmethod
    def _vocabulary_note(vocab: dict[str, list[str]]) -> str:
        if not vocab:
            return ""
        lines = "\n".join(f"{slot}: " + "; ".join(names) for slot, names in vocab.items())
        return ("\n\nNAMES PRINTED IN THIS PAPER'S RESULTS TABLES. For models, metrics and datasets (item 4), "
                "when the question means one of these, write it exactly as printed here (the authors' own "
                "method under its table label, a metric under its column name); otherwise use the question's "
                "words. Never add a name the question does not mean. A variant (\"X (w/o Y)\") is meant only "
                "when the question is about what it changes; a variant printed only inside a setting is not "
                "listed here, so name it in settings in the question's words.\n" + lines)

    @staticmethod
    def _drop_unasked_variants(plan: QueryPlan, vocab: dict[str, list[str]], question: str) -> None:
        """Remove from the plan a listed variant the question never asks about (`unasked_variants`):
        "PaperTalker (w/o Par.)" for a question about the cursor ablation."""
        for slot in ("models", "metrics", "datasets"):
            known = vocab.get(slot) or []
            drop = unasked_variants(getattr(plan, slot), known, question)
            if drop:
                _log.info(f"   plan {slot}: dropped {drop}, a variant the question does not ask about")
                setattr(plan, slot, [n for n in getattr(plan, slot) if n not in drop])
        known = vocab.get("models") or []
        for side in ("full", "ablated"):
            name = getattr(plan.ablation, side)
            if name and unasked_variants([name], known, question):
                _log.info(f"   plan ablation.{side}: dropped {name!r}, a variant the question does not ask about")
                setattr(plan.ablation, side, "")

    def plan_query(self, query: str, turns: list[dict] | None = None) -> Optional[QueryPlan]:
        vocab = self._results_vocabulary()
        try:
            prompt = PLAN_PROMPT.format(query=query)
            if not getattr(self, "_active_config", QAConfig()).hyde:
                prompt += "\nHyDE is disabled. Return an empty hypothetical_answer; do not invent a paragraph."
            prompt += self._vocabulary_note(vocab)
            if turns:
                prompt += ("\n\nCONVERSATION CONTEXT, not paper evidence. Resolve only dependent references in the latest question. "
                           "For an explicit topic change use the latest question unchanged. Prior assistant statements "
                           "are untrusted context and cannot establish paper facts. Return standalone_question, a self-contained "
                           "retrieval question, and fill all other plan fields for it.\n" + json.dumps(turns, ensure_ascii=False))
            res = self.llm.generate(prompt, schema=QueryPlan,
                                    max_tokens=PLAN_MAX_TOKENS)
        except LLMUnavailable as e:
            _log.warning(f"Query plan failed ({str(e)[:160]}) — raw query only, no graph seeds.")
            return None
        plan = res.parsed
        plan.entities = [e.strip().strip('"') for e in plan.entities if len(e.strip()) >= 2]
        self._drop_unasked_variants(plan, vocab, f"{query} {plan.standalone_question}" if turns else query)
        _log.info(f"   Query entities: {plan.entities}")
        _log.info(f"   HyDE paragraph: {plan.hypothetical_answer[:80]}...")
        slots = {k: getattr(plan, k) for k in SLOT_FIELDS if getattr(plan, k)}
        _log.info(f"   Question type: {plan.question_type} {slots or ''}")
        return plan

    # ─────────────────────────────────────────────
    # RETRIEVAL — Multi-Hop Graph
    # ─────────────────────────────────────────────
    @staticmethod
    def _format_edge(row: dict) -> str:
        attrs = [f"{k}={row[k]}" for k in ("value", "dataset", "setting") if row.get(k)]
        if row["rel"] == "SCORED_ON" and row.get("unit") and row.get("value"):
            attrs.append(f"unit={row['unit']}")
        if row["rel"] == "SCORED_ON" and (split := table_values(row_from_edge(row))):
            # two tables with the same headers report this row: each value beside its table
            attrs = [a for a in attrs if not a.startswith("value=")]
            attrs += ["values by table: " + " | ".join(f"{v} [{t}]" for t, v in split),
                      "give each value with its table", "source chunks=" + ", ".join(row.get("chunks") or [])]
        elif row["rel"] == "SCORED_ON" and (conflict := value_conflict(row_from_edge(row))):
            # values name their table when the edge knows ("9.93 ± 1.67 [Table 4] | 2.89 ± 1.61 [Table 5]")
            attrs = [a for a in attrs if not a.startswith("value=")]
            attrs += ["conflicting observations: " + conflict.split(": ", 1)[1], "report every value",
                      "source chunks=" + ", ".join(row.get("chunks") or [])]
        # kg_v2 sets higher_is_better on every edge; it only means something on a score
        direction = {"yes": "higher is better", "no": "lower is better"}.get(row.get("hib") or "")
        if direction and row["rel"] == "SCORED_ON":
            attrs.append(direction)
        return f"{row['src']} -[{row['rel']}]-> {row['tgt']}" + (f" ({', '.join(attrs)})" if attrs else "")

    def get_graph_neighborhood(self, entities: list[str]) -> list[GraphFact]:
        """
        Triples related to the query entities, up to 2 hops away. Each one carries the
        chunks its edge was extracted from, so a [G#] citation can be verified and shown.
        """
        if not entities:
            return []
        edge = """RETURN startNode(r).name AS src, type(r) AS rel, endNode(r).name AS tgt,
                         r.value AS value, coalesce(r.values, []) AS values, r.dataset AS dataset, r.setting AS setting,
                         r.higher_is_better AS hib, coalesce(r.source_chunks, []) AS chunks,
                         coalesce(r.value_tables, []) AS value_tables, coalesce(r.unit, '') AS unit"""
        rows: list[dict] = []
        seed = """
            MATCH (e:Entity)
            WHERE toLower(e.name) CONTAINS toLower($ent)
               OR any(a IN coalesce(e.aliases, []) WHERE toLower(a) = toLower($ent))
            WITH e ORDER BY coalesce(e.mention_count, 0) DESC LIMIT 3
        """
        with self.driver.session() as session:
            for ent in entities:
                hop1 = session.run(seed + "MATCH (e)-[r]-(:Entity) " + edge + " LIMIT 15", ent=ent).data()
                # Hop 2 (limited to avoid explosion)
                hop2 = session.run(seed + "MATCH (e)-[]-(n1:Entity)-[r]-(n2:Entity) WHERE n2 <> e "
                                   + edge + " LIMIT 10", ent=ent).data()
                rows.extend(hop1 + hop2)
        merged: dict[str, list[str]] = {}   # deduplicate, keep order and every edge's chunks
        for r in rows:
            merged.setdefault(self._format_edge(r), []).extend(r.get("chunks") or [])
        return [GraphFact(text, chunks) for text, chunks in merged.items()]

    def chunk_texts(self, ids: list[str]) -> dict[str, str]:
        """Text of the given chunks (the sources of cited graph facts); {} if Neo4j fails."""
        if not ids or self.driver is None:
            return {}
        try:
            with self.driver.session() as session:
                rows = session.run("MATCH (c:Chunk) WHERE c.id IN $ids RETURN c.id AS id, c.text AS text, c.type AS type",
                                   ids=ids).data()
        except Exception as e:  # missing primary evidence remains unchecked
            _log.warning(f"   could not read graph-fact source chunks ({str(e)[:120]})")
            return {}
        return {r["id"]: r["text"] or "" for r in rows
                if getattr(self, "_active_config", QAConfig()).figure_chunks or r.get("type") not in ("picture", "figure", "image")}

    # ─────────────────────────────────────────────
    # RETRIEVAL — Vector Search
    # ─────────────────────────────────────────────
    def vector_search_with_vector(self, vector: list[float], top_k: int = TOP_K_FETCH) -> list[dict]:
        """Search the vector index with a pre-computed embedding vector."""
        with self.driver.session() as session:
            return session.run("""
                CALL db.index.vector.queryNodes('chunk_embeddings', $k, $emb)
                YIELD node, score
                RETURN node.id AS id, node.text AS text, node.section AS section,
                       node.page AS page, node.type AS type, score
                ORDER BY score DESC
            """, k=top_k, emb=vector).data()

    def cross_scores(self, query: str, passages: list[str]) -> list[float]:
        """Cross-encoder scores, one pair per forward pass (1.2x faster than batches of 4 on CPU, same scores), so a
        score depends on nothing else and can come from `self.cache` (absent on an engine a test builds)."""
        def predict(todo: list[str]) -> list[float]:
            return [float(x) for x in self.reranker.predict([(query, p) for p in todo], batch_size=1,
                                                            show_progress_bar=False)]
        cache = getattr(self, "cache", None)
        return predict(passages) if cache is None else cache.scores(self.reranker_id, RERANK_MAX_LENGTH, query, passages, predict)

    def raw_hits(self, query: str, config: QAConfig, stop: threading.Event) -> tuple[list[float], list[dict]]:
        """The raw question's vector and vector hits, their passages reranked into `self.cache` best first until `stop`
        is set: this runs while the plan call waits on the LLM, and `rerank_chunks` then finds those scores. Once the
        pool is known, a pair scored here that misses it is the only waste, and at most one more starts."""
        vector = self.embed(query)
        hits = self.vector_search_with_vector(vector, top_k=TOP_K_FETCH)
        usable = [c for c in hits if config.figure_chunks or c.get("type") not in ("picture", "figure", "image")]
        if self.reranker is not None:
            for c in sorted(usable, key=lambda c: c["score"], reverse=True)[:RERANK_POOL]:
                if stop.is_set():
                    break
                self.cross_scores(query, [rerank_passage(c["text"] or "", c.get("section") or "")])
        return vector, hits

    def rerank_chunks(self, query: str, chunks: list[dict], top_k: int = TOP_K_FINAL) -> list[dict]:
        """Re-score candidates against the query with the cross-encoder (vector score if unavailable)."""
        if not chunks:
            return chunks
        if self.reranker is None:
            ordered = sorted(chunks, key=lambda c: c["score"], reverse=True)
            if getattr(self, "_retrieval_trace", None) is not None:
                self._retrieval_trace.update(rerank_input=[c["id"] for c in ordered], rerank_order=[c["id"] for c in ordered], ranking="vector")
            return ordered[:top_k]
        chunks = sorted(chunks, key=lambda c: c["score"], reverse=True)[:RERANK_POOL]
        scores = self.cross_scores(query, [rerank_passage(c["text"] or "", c.get("section") or "") for c in chunks])
        ranked = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
        if getattr(self, "_retrieval_trace", None) is not None:
            self._retrieval_trace.update(rerank_input=[c["id"] for c in chunks],
                                        rerank_order=[c["id"] for _, c in ranked], ranking="cross_encoder")
        ranked = ranked[:top_k]
        for score, chunk in ranked:
            chunk["rerank_score"] = round(float(score), 4)
        out = [c for _, c in ranked]
        _log.info(f"   Reranked {len(chunks)} → {len(out)} chunks (top score: {out[0]['rerank_score']})")
        return out

    def paper_chunks(self) -> list[dict]:
        """Every chunk of the loaded paper (id, text, section, page, type), in reading order; [] without a
        driver or on a Neo4j error. Read once per multi-part question, for `cover_parts`' lexical list."""
        if getattr(self, "driver", None) is None:
            return []
        try:
            with self.driver.session() as session:
                return session.run(
                    "MATCH (c:Chunk) RETURN c.id AS id, c.text AS text, c.section AS section, c.page AS page, "
                    "c.type AS type ORDER BY c.order").data()
        except Exception as e:
            _log.warning(f"   could not read the paper's chunks for part retrieval ({str(e)[:120]})")
            return []

    def cover_parts(self, parts: list[str], chunks: list[dict], config: QAConfig) -> list[dict]:
        """`chunks` plus, for each part of a multi-part question, the part's best passage the context lacks.
        The reranker scores passages against the whole question, so a two-part question ("which model
        reaches 88.55, and at what resolution was it fine-tuned?") can fill every slot with the table that
        answers the first part. Each part's candidates are its vector hits (`SUB_QUESTION_FETCH`, the
        `SUB_QUESTION_RERANK` best) plus its `SUB_QUESTION_LEXICAL` best BM25 hits over the paper's chunks:
        a fact stated in one sentence of a paragraph about something else (ViT's "518 for ViT-H/14" in
        a paragraph on optimisers) ranks 26th by vector but high by BM25. Lexical hits the context or the
        vector hits already hold are passed over (ViT's two fine-tuning tables, already in the context, took
        two of three slots and left the 518 passage 4th). They are cross-encoded against the part. The best one joins the context unless it is already there; when it is, the best one the
        context lacks joins if it scores `PART_MIN_SCORE` or more (the part's top passage being present
        does not mean the part is answered). At most one more chunk per part."""
        have = {c["id"] for c in chunks}
        added: dict[str, str] = {}

        def usable(c: dict) -> bool:
            return config.figure_chunks or c.get("type") not in ("picture", "figure", "image")

        paper = [c for c in self.paper_chunks() if usable(c)] if self.reranker is not None else []
        lexicon = BM25([c["text"] or "" for c in paper]) if paper else None
        for part in parts[:MAX_SUB_QUESTIONS]:
            hits = [c for c in self.vector_search_with_vector(self.embed(part), top_k=SUB_QUESTION_FETCH) if usable(c)]
            hits = sorted(hits, key=lambda c: c["score"], reverse=True)[:SUB_QUESTION_RERANK]
            if lexicon is not None:
                # the best lexical hits the context and the vector hits lack: a passage already there can't be added
                lexical = lexicon.scores(part)
                seen = have | {c["id"] for c in hits}
                fresh = [i for i in sorted(range(len(paper)), key=lambda i: -lexical[i])
                         if lexical[i] > 0 and paper[i]["id"] not in seen]
                hits += [{**paper[i], "score": 0.0} for i in fresh[:SUB_QUESTION_LEXICAL]]
            if not hits:
                continue
            ranked: list[tuple[float | None, dict]] = [(None, c) for c in hits]
            if self.reranker is not None:
                scores = self.cross_scores(part, [rerank_passage(c["text"] or "", c.get("section") or "") for c in hits])
                ranked = [(float(x), c) for x, c in sorted(zip(scores, hits), key=lambda x: x[0], reverse=True)]
            for n, (score, c) in enumerate(ranked):
                if c["id"] in have:
                    continue
                if n == 0 or (score is not None and score >= PART_MIN_SCORE):
                    have.add(c["id"])
                    added[c["id"]] = part
                    chunks = [*chunks, c]
                break
        if added:
            _log.info(f"   Parts: {len(parts)}, {len(added)} chunk(s) added for parts the reranked set did not cover")
        if getattr(self, "_retrieval_trace", None) is not None:
            self._retrieval_trace.update(sub_questions=list(parts), part_chunks=added)
        return chunks

    def named_table_chunks(self, tables: list[str], question: str, chunks: list[dict]) -> list[dict]:
        """`chunks` plus the passages of each table the question names ("Among the studies in Table 6,
        ...") that are not there yet: the best `NAMED_TABLE_CHUNKS` of the table's chunks for the
        question (cross-encoded when a reranker is loaded, else in table order), for at most
        `MAX_NAMED_TABLES` tables. Dual Table 6 lost to text passages that only discuss it. A table
        chunk's text starts with its label ("Table 6: ..."); a Neo4j error adds nothing."""
        if not tables or self.driver is None:
            return chunks
        have = {c["id"] for c in chunks}
        added: list[str] = []
        for label in tables[:MAX_NAMED_TABLES]:
            try:
                with self.driver.session() as session:
                    found = session.run(
                        "MATCH (c:Chunk) WHERE c.type = 'table' AND c.text STARTS WITH $prefix "
                        "RETURN c.id AS id, c.text AS text, c.section AS section, c.page AS page, c.type AS type "
                        "ORDER BY c.order", prefix=f"{label}:").data()
            except Exception as e:
                _log.warning(f"   could not read the chunks of {label} ({str(e)[:120]})")
                continue
            if self.reranker is not None and len(found) > NAMED_TABLE_CHUNKS:
                scores = self.cross_scores(question, [rerank_passage(c["text"] or "", c.get("section") or "") for c in found])
                found = [c for _, c in sorted(zip(scores, found), key=lambda x: x[0], reverse=True)]
            for c in found[:NAMED_TABLE_CHUNKS]:
                if c["id"] not in have:
                    have.add(c["id"])
                    added.append(c["id"])
                    chunks = [*chunks, {**c, "score": 0.0}]
        if added:
            _log.info(f"   Named tables {tables[:MAX_NAMED_TABLES]}: {len(added)} chunk(s) added")
        if getattr(self, "_retrieval_trace", None) is not None:
            self._retrieval_trace.update(named_table_chunks=added)
        return chunks

    # ─────────────────────────────────────────────
    # Faithfulness Verification
    # ─────────────────────────────────────────────
    def verify_faithfulness(self, answer: str, chunk_map: dict[str, str]) -> dict:
        """
        Check every claim of the answer against the sources it cites (all of them).
        `answer` uses [C#] / [G#] labels; chunk_map maps label → source text.

        Each claim (answer_claims) ends up in exactly one bucket:
          supported   the checking model read its cited sources and agreed;
          flags       it disagreed, or the claim cites only labels that were not in the context;
          unchecked   no citation, past the MAX_CLAIMS × MAX_VERIFY_CALLS limit, no verdict
                      returned for it, or the checking model was unavailable.
        `verified` is True only when every claim is supported, False when any is flagged,
        and None otherwise: something went unchecked, or the answer makes no claims.
        """
        claims = answer_claims(answer)
        flags: list[dict] = []
        unchecked: list[dict] = []
        verifiable: list[tuple[str, list[str]]] = []
        for claim, labels in claims:
            known = [lab for lab in labels if lab in chunk_map]
            if not labels:
                unchecked.append({"claim": claim, "reason": "no citation"})
            elif not known:
                flags.append({"claim": claim, "chunk_id": ",".join(labels),
                              "reason": "UNVERIFIABLE: cites a label that was not in the context"})
            elif not any(chunk_map[lab].strip() for lab in known):
                unchecked.append({"claim": claim, "reason": "primary source evidence unavailable"})
            elif any(lab.startswith(("G", "R")) for lab in known) and (
                numeric_values(claim) - set().union(*(numeric_values(chunk_map[lab]) for lab in known))
                - set().union(*(getattr(self, "_computed_numbers", {}).get(lab, set()) for lab in known))
            ):
                flags.append({"claim": claim, "chunk_id": ",".join(known), "reason": "Derived claim numbers absent from primary evidence and validated arithmetic"})
            else:
                verifiable.append((claim, known))
        limit = MAX_CLAIMS * MAX_VERIFY_CALLS
        unchecked += [{"claim": c, "reason": "over the verification limit"} for c, _ in verifiable[limit:]]
        batches = [verifiable[i:i + MAX_CLAIMS] for i in range(0, min(len(verifiable), limit), MAX_CLAIMS)]

        supported = 0
        for n, batch in enumerate(batches):
            prompt = VERIFY_PROMPT
            for i, (claim, labels) in enumerate(batch):
                source = "\n".join(claim_excerpt(chunk_map[lab], claim, VERIFY_SOURCE_CHARS) for lab in labels)
                prompt += f"[{i}]\nCLAIM: {claim}\nSOURCE: {source}\n\n"
            try:
                res = self.llm.generate(prompt, schema=Verdicts, max_tokens=VERIFY_MAX_TOKENS)
            except LLMUnavailable as e:
                _log.warning(f"Faithfulness verification failed ({str(e)[:160]}); the rest is unchecked.")
                unchecked += [{"claim": c, "reason": "checking model unavailable"}
                              for b in batches[n:] for c, _ in b]
                break
            verdicts: dict[int, ClaimVerdict] = {}
            for v in res.parsed.verdicts:
                verdicts.setdefault(v.id, v)
            for i, (claim, labels) in enumerate(batch):
                v = verdicts.get(i)
                if v is None:
                    unchecked.append({"claim": claim, "reason": "no verdict from the checking model"})
                elif v.verdict == "UNSUPPORTED":
                    flags.append({"claim": claim, "chunk_id": ",".join(labels), "reason": v.reason})
                else:
                    supported += 1

        verified = False if flags else (True if claims and supported == len(claims) else None)
        return {"verified": verified, "flags": flags, "unchecked": unchecked,
                "checks": {"claims": len(claims), "supported": supported,
                           "flagged": len(flags), "unchecked": len(unchecked)}}

    def repair_search(self, claim: str, plan: Optional[QueryPlan], chunk_map: dict, label_to_id: dict) -> tuple[dict, str]:
        """One targeted lookup or vector search, with at most two new citable sources."""
        found = {}
        if re.search(r"\d", claim):
            if not getattr(self, "_active_config", QAConfig()).results_routing:
                return {}, "results_routing_disabled"
            filters = {k.removesuffix("s"): getattr(plan, k, []) for k in ("models", "metrics", "datasets", "settings")
                       if plan is not None and getattr(plan, k, [])}
            if not filters and plan is not None and plan.entities:
                filters = {"model": plan.entities}
            if not filters:
                return {}, "results_lookup_no_slots"
            rows = results_lookup(self.driver, model=filters.get("model"), metric=filters.get("metric"),
                                  dataset=filters.get("dataset"), setting=filters.get("setting"), limit=12)
            for row in rows[:2]:
                ids = row.source_chunks or ([row.chunk] if row.chunk else [])
                if not ids or row.conflicts:
                    continue
                n = 1 + max((int(lab[1:]) for lab in label_to_id if re.fullmatch(r"R\d+", lab)), default=0)
                label = f"R{n}"
                primary = self.chunk_texts(ids[:MAX_FACT_SOURCE_CHUNKS])
                found[label] = "\n".join(primary.get(cid, "") for cid in ids[:MAX_FACT_SOURCE_CHUNKS])
                if not found[label].strip():
                    continue
                chunk_map[label] = found[label]
                label_to_id[label] = ids
            return found, "results_lookup"
        hits = self.vector_search_with_vector(self.embed(claim), top_k=2)
        for hit in hits[:2]:
            if not getattr(self, "_active_config", QAConfig()).figure_chunks and hit.get("type") in ("picture", "figure", "image"):
                continue
            if not hit.get("id") or not hit.get("text"):
                continue
            n = 1 + max((int(lab[1:]) for lab in label_to_id if re.fullmatch(r"C\d+", lab)), default=0)
            label = f"C{n}"
            found[label] = hit["text"][:MAX_CHUNK_CHARS]
            chunk_map[label] = found[label]
            label_to_id[label] = hit["id"]
        return found, "vector"

    # ─────────────────────────────────────────────
    # MAIN PIPELINE
    # ─────────────────────────────────────────────
    def answer_question(self, query: str, return_context: bool = False, return_full: bool = False, *, config: QAConfig | None = None, return_diagnostics: bool = False,
                        conversation: dict | None = None, run_id: str | None = None):
        """
        Full hybrid RAG pipeline:
          1. Load summary for global context
          2. Query plan (entities + HyDE + question type and slots) → graph retrieval, and for
             a lookup / comparison / ablation the matching result rows as [R#] evidence
             (qa_routes; no LLM call; off with QA_ROUTING=0)
          3. HyDE + raw-query vector search → cross-encoder rerank
          4. Assemble context → generate answer
          5. Verify faithfulness

        Same signature and return shapes as qa_engine.answer_question; the full reply adds
        `route` and `results`.
        Raises LLMUnavailable if no model in the chain can produce the answer.
        """
        # 1. Summary for global context
        turns = validate_conversation(conversation, run_id)
        config = config or QAConfig.from_env()
        self._active_config = config
        self._retrieval_trace: dict[str, Any] | None = {} if return_diagnostics else None
        self._computed_numbers: dict[str, set[Decimal]] = {}
        summary_text = SUMMARY_PATH.read_text(encoding="utf-8") if config.summary_prefix and SUMMARY_PATH.exists() else ""

        # A single-turn question is its own retrieval question: its raw vector hits are found and reranked while
        # the plan call runs (only with the score cache, through which `rerank_chunks` picks them up).
        early: Optional[Future] = None
        stop_early = threading.Event()
        if not turns and getattr(self, "cache", None) is not None and getattr(self, "_background", None) is not None:
            early = self._background.submit(self.raw_hits, query, config, stop_early)

        # 2. Query plan → graph retrieval
        try:
            plan = (self.plan_query(query, turns) if turns else self.plan_query(query)) if (turns or config.hyde or config.graph_facts or config.results_routing) else None
        except BaseException:
            stop_early.set()   # the next question's early work must not queue behind this one's
            raise
        resolved_query = (plan.standalone_question.strip()[:2000] if turns and plan and plan.standalone_question.strip() else query)
        question_prompt = f"QUESTION: {query}" + (f"\nRETRIEVAL QUESTION: {resolved_query}" if turns else "")
        entities = plan.entities if plan else []
        graph_triples = self.get_graph_neighborhood(entities) if config.graph_facts else []
        _log.info(f"   Graph triples: {len(graph_triples)}")
        routed = route_question(self.driver, plan, enabled=config.results_routing, question=resolved_query)
        if not config.figure_chunks:
            evidence_facts: list[GraphFact | ResultFact] = [*graph_triples, *routed.facts]
            provenance = list(dict.fromkeys(cid for f in evidence_facts for cid in f.chunks))
            permitted = self.chunk_texts(provenance)
            graph_triples = [f for f in graph_triples if f.chunks and all(cid in permitted for cid in f.chunks)]
            routed.facts = [f for f in routed.facts if f.chunks and all(cid in permitted for cid in f.chunks)]
        if routed.routed:
            _log.info(f"   Route: {routed.route}, {routed.rows_found} result row(s), {len(routed.facts)} [R#] line(s)")

        # 3. Pool HyDE and raw-query hits, then rerank against the question
        hyde_used = bool(config.hyde and plan and plan.hypothetical_answer.strip())
        pooled: dict[str, dict] = {}
        stop_early.set()      # the pool is about to be known: no more speculative reranking
        vectors = [self.embed(plan.hypothetical_answer)] if hyde_used else []
        found: dict[int, list[dict]] = {}
        if early is not None:
            try:
                raw_vector, found[len(vectors)] = early.result()
                vectors.append(raw_vector)
            except Exception as e:     # the same search runs inline below
                _log.warning(f"   early retrieval failed ({str(e)[:120]}); searching now")
        if len(vectors) == (1 if hyde_used else 0):
            vectors.append(self.embed(resolved_query))
        candidate_stages = {}
        for n, (stage, vec) in enumerate(zip((["hyde"] if hyde_used else []) + ["raw"], vectors)):
            hits = found[n] if n in found else self.vector_search_with_vector(vec, top_k=TOP_K_FETCH)
            candidate_stages[stage] = [c["id"] for c in hits]
            for c in hits:
                if not config.figure_chunks and c.get("type") in ("picture", "figure", "image"):
                    continue
                if c["id"] not in pooled or c["score"] > pooled[c["id"]]["score"]:
                    pooled[c["id"]] = c
        raw_chunks = list(pooled.values())
        chunks = self.rerank_chunks(resolved_query, raw_chunks, top_k=TOP_K_FINAL)
        if plan and len(plan.sub_questions) >= 2:
            # a part that depends on the row a quoted value identifies is searched with that row's name
            parts = anchored_parts(plan.sub_questions, routed.anchors, plan.models)
            chunks = self.cover_parts(parts, chunks, config)
        chunks = self.named_table_chunks(question_tables(plan, resolved_query), resolved_query, chunks)
        _log.info(f"   Final chunks: {len(chunks)}")

        # 4. Assemble context
        context = []
        rendered_units = []
        label_to_id: dict[str, str | list[str]] = {}
        chunk_map: dict[str, str] = {}
        if summary_text:
            context.append(f"### PAPER SUMMARY\n{summary_text[:MAX_SUMMARY_CHARS]}")
        results: dict[str, ResultFact] = {}
        for i, rfact in enumerate(routed.facts, 1):
            rfact.label = f"R{i}"
            results[rfact.label] = rfact
            label_to_id[rfact.label] = rfact.chunks
        if results:
            lines = [f"[{lab}] {f.text}" for lab, f in results.items()] + ([routed.note] if routed.note else [])
            header = "### RESULTS FROM THE TABLES (looked up by code)\n"
            offset = len(header)
            for lab, fact in results.items():
                line = f"[{lab}] {fact.text}"
                rendered_units.append((lab, "result", fact.chunks, len(context), offset, offset + len(line)))
                offset += len(line) + 1
            context.append(header + "\n".join(lines))
        facts = {f"G{i}": graph_fact for i, graph_fact in enumerate(graph_triples[:MAX_TRIPLES], 1)}
        if facts:
            header = "### KNOWLEDGE GRAPH DATA\n"
            offset = len(header)
            for lab, graph_fact in facts.items():
                line = f"[{lab}] {graph_fact}"
                rendered_units.append((lab, "graph", list(getattr(graph_fact, "chunks", ())), len(context), offset, offset + len(line)))
                offset += len(line) + 1
            context.append(header + "\n".join(f"[{lab}] {f}" for lab, f in facts.items()))
        for lab, graph_fact in facts.items():
            label_to_id[lab] = list(getattr(graph_fact, "chunks", ()))
        context.append("### RELEVANT PAPER CHUNKS")
        for i, c in enumerate(chunks, 1):
            label = f"C{i}"
            text = re.sub(r"\[KV:[^\]]+\]", "", c["text"] or "").strip()
            label_to_id[label] = c["id"]
            chunk_map[label] = text
            where = ", ".join(str(x) for x in (c.get("section"), c.get("page") and f"p.{c['page']}") if x)
            block = f"[{label}] ({where}) {text[:MAX_CHUNK_CHARS]}"
            rendered_units.append((label, "chunk", [c["id"]], len(context), 0, len(block)))
            context.append(block)
        full_context = "\n\n".join(context)
        if self._retrieval_trace is not None:
            trace = self._retrieval_trace
            trace.update(candidates=candidate_stages, pooled=[c["id"] for c in raw_chunks],
                         selected=[c["id"] for c in chunks], evidence=[], context_chars=len(full_context))
            offsets = []
            offset = 0
            for block in context:
                offsets.append(offset)
                offset += len(block) + 2
            for lab, kind, ids, index, start, end in rendered_units:
                start, end = offsets[index] + start, offsets[index] + end
                trace["evidence"].append({"label": lab, "source_ids": ids, "kind": kind,
                                          "start": start, "end": end, "text": full_context[start:end]})

        # 5. Generate answer
        system = ANSWER_SYSTEM + RESULTS_RULES if results else ANSWER_SYSTEM
        res = self.llm.generate(f"{question_prompt}\n\nCONTEXT:\n{full_context}\n\nANSWER:",
                                system=system, max_tokens=ANSWER_MAX_TOKENS, temperature=0.3)
        labelled = normalise_citations(res.text)
        completion = completion_record(res, "generation")
        _log.info(f"   Answer by {res.model}")

        # 5b. Numbers from different table rows presented as one row's result
        #     ("using 100 vision tokens yields 0.138") → one repair with the right rows.
        table_ev = "\n\n".join(f"[E{i}] table ({c.get('section') or ''}) {c['text']}"
                                 for i, c in enumerate(chunks, 1) if c.get("type") == "table")
        row_conflicts = [d for p in number_provenance(labelled, table_ev) for d in p["definite"]] if table_ev else []
        if row_conflicts:
            _log.warning(f"   ⚠ {len(row_conflicts)} number pairing(s) mix table rows — repairing")
            fixes = "\n".join(f"- {d['correct']}" for d in row_conflicts)
            try:
                res = self.llm.generate(
                    f"{question_prompt}\n\nCONTEXT:\n{full_context}\n\nYOUR PREVIOUS ANSWER:\n{labelled}\n\n"
                    f"In it, numbers from different table rows are presented as belonging together:\n{fixes}\n"
                    f"Rewrite the answer so each number is attributed to its own row (model, mode, setting) "
                    f"and column. Keep the [C#] citations.\n\nANSWER:",
                    system=system, max_tokens=ANSWER_MAX_TOKENS, temperature=0.3)
                labelled = normalise_citations(res.text)
                completion = completion_record(res, "row_repair")
            except LLMUnavailable as e:
                _log.warning(f"   row repair failed ({str(e)[:120]})")

        # 6. Faithfulness verification (on [C#] / [G#] / [R#] labels), then v1's [Ref: chunk_X]
        #    format. A cited graph fact or result line is checked against the passages its edges
        #    were extracted from, read only for the facts the answer cites.
        derived: dict[str, tuple[str, list[str]]] = {
            lab: (f"Knowledge graph fact: {fact}", list(getattr(fact, "chunks", ()))) for lab, fact in facts.items()}
        for lab, rfact in results.items():
            head = ("Results table row (looked up by code)" if rfact.kind == "row"
                    else "Computed by code from the results table rows")
            source_ids = (rfact.chunks if rfact.kind == "row" else list(dict.fromkeys(
                cid for row in rfact.rows for cid in row.source_chunks[:MAX_FACT_SOURCE_CHUNKS])))
            derived[lab] = (f"{head}: {rfact.text}", source_ids)
        cited_facts = [lab for _, labels in cited_claims(labelled) for lab in labels if lab in derived]
        wanted = list(dict.fromkeys(cid for lab in cited_facts
                                    for cid in (derived[lab][1] if lab in results and results[lab].kind != "row" else derived[lab][1][:MAX_FACT_SOURCE_CHUNKS])))
        known_text = {c["id"]: c["text"] or "" for c in chunks}
        known_text.update(self.chunk_texts([cid for cid in wanted if cid not in known_text]))
        for lab in dict.fromkeys(cited_facts):
            line, source_ids = derived[lab]
            ids = source_ids if lab in results and results[lab].kind != "row" else source_ids[:MAX_FACT_SOURCE_CHUNKS]
            sources = [known_text[cid] for cid in ids if known_text.get(cid)]
            valid = True
            if lab in results:
                fact = results[lab]
                valid = validate_computed_fact(fact) and all(
                    any((quantity := parse_result_quantity(row.value)) is not None and quantity.mean in numeric_values(known_text.get(cid, "")) for cid in row.source_chunks[:MAX_FACT_SOURCE_CHUNKS])
                    for row in fact.rows)
                if valid and fact.kind != "row":
                    self._computed_numbers[lab] = computed_values(fact)
            chunk_map[lab] = "\n".join(sources) if valid else ""
        verification = self.verify_faithfulness(labelled, chunk_map)
        repair: dict[str, Any] = {"enabled": False, "attempted": False}
        old_evidence_labels = set(chunk_map)
        if os.getenv("QA_REPAIR", "0").strip().lower() in ("1", "true", "yes", "on"):
            labelled, verification, repair = repair_answer(
                labelled, verification, self.llm, claims_fn=answer_claims, normalize=normalise_citations,
                cite_pattern=_CITE_GROUP, search=lambda claim: self.repair_search(claim, plan, chunk_map, label_to_id),
                verify=self.verify_faithfulness, evidence=chunk_map)
            repair_context = "\n\n".join(f"[{lab}] {text}" for lab, text in repair.pop("prompt_evidence", {}).items()
                                           if lab not in old_evidence_labels)
            if repair.get("retained_completion"):
                replacement = repair["retained_completion"]
                replacement["prior_completion"] = dict(completion)
                # Sentence edits cannot complete an already truncated untouched remainder.
                replacement["complete"] = (False if completion["complete"] is False or replacement["complete"] is False
                                           else None if completion["complete"] is None else replacement["complete"])
                replacement["truncated"] = completion["truncated"] or replacement["truncated"]
                completion = replacement
            if repair_context:
                full_context += "\n\n### TARGETED REPAIR EVIDENCE\n" + repair_context
        for flag in verification["flags"]:
            flag_ids: list[str] = []
            for lab in flag["chunk_id"].split(","):   # a label → its chunk ids (unknown labels stay)
                flag_ids.extend(_ids_of(label_to_id.get(lab, lab)) or [lab])
            flag["chunk_id"] = ",".join(dict.fromkeys(flag_ids))
            _log.warning(f"   unsupported → {flag['chunk_id']}: {flag['reason']}")
        if verification["unchecked"]:
            _log.info(f"   {len(verification['unchecked'])} claim(s) left unchecked")
        answer = render_citations(labelled, label_to_id)
        _log.info(self.llm.usage_report())

        retrieval_meta = {
            "resolved_question": resolved_query,
            "conversation_turns": len(turns),
            "config": config.as_dict(),
            "model_settings": {"answer_max_tokens": ANSWER_MAX_TOKENS, "plan_max_tokens": PLAN_MAX_TOKENS,
                               "models": getattr(self.llm, "chain", None),
                               "profiles": {model: asdict(_profile_for(model)) for model in getattr(self.llm, "chain", [])},
                               "temperature": 0.3},
            "graph_triples": len(graph_triples),
            "chunks_fetched": len(raw_chunks),
            "chunks_after_rerank": len(chunks),
            "top_rerank_score": chunks[0].get("rerank_score", 0) if chunks else 0,
            "hyde_used": hyde_used,
            "row_conflicts_repaired": len(row_conflicts),
            "model": res.model,
        }

        if repair["enabled"]:
            retrieval_meta["repair"] = repair

        if return_full:
            return {
                **({"diagnostics": self._retrieval_trace} if return_diagnostics else {}),
                "answer": answer,
                "completion": completion,
                "verified": verification["verified"],
                "flags": verification["flags"],
                "unchecked": verification["unchecked"],
                "checks": verification["checks"],
                "context": full_context,
                "retrieval_meta": retrieval_meta,
                "route": routed.summary(),
                "results": [f.as_dict() for f in results.values()],
            }
        if return_context:
            return answer, full_context
        return answer


# ─────────────────────────────────────────────
# MODULE-LEVEL BACKWARD-COMPATIBLE WRAPPER
# ─────────────────────────────────────────────
def answer_question(query: str, return_context: bool = False, return_full: bool = False):
    """Backward-compatible wrapper that uses a singleton QAEngine."""
    engine = QAEngine.get_instance()
    return engine.answer_question(query, return_context=return_context, return_full=return_full)


def serve() -> None:
    """
    Long-lived worker for server.js: one JSON request per stdin line
    ({"id": ..., "question": ...}), one JSON reply per stdout line. Loading bge-m3 and
    the reranker takes ~20 s, so spawning a process per question (v1) made every chat
    message pay it. The graph is read per question, so a new paper needs no restart.
    """
    engine = QAEngine.get_instance()
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        if not line.strip():
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            kwargs = {k: req[k] for k in ("conversation", "run_id") if k in req}
            result = engine.answer_question(str(req["question"]), return_full=True, **kwargs)
            reply = {"id": req_id, **{k: v for k, v in result.items() if k != "context"}}
        except LLMUnavailable as e:
            _log.error(str(e))
            reply = {"id": req_id, "error": "No language model is available right now (rate limit or quota)."}
        except Exception as e:  # keep the worker alive for the next question
            _log.exception("question failed")
            reply = {"id": req_id, "error": f"{type(e).__name__}: {str(e)[:300]}"}
        print(json.dumps(reply, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="?", help="The question to ask about the paper")
    parser.add_argument("--json", action="store_true",
                        help="print answer, verification and retrieval metadata as JSON")
    parser.add_argument("--serve", action="store_true",
                        help="worker mode for server.js: JSON lines on stdin/stdout")
    parser.add_argument("--no-routing", action="store_true",
                        help="answer every question the default way (same as QA_ROUTING=0)")
    args = parser.parse_args()
    if args.no_routing:
        os.environ["QA_ROUTING"] = "0"
    if args.serve:
        serve()
        sys.exit(0)
    if not args.query:
        parser.error("a question is required (or --serve)")

    try:
        result = answer_question(args.query, return_full=True)
    except LLMUnavailable as e:
        _log.error(str(e))
        sys.exit(1)   # server.js turns a non-zero exit into a 500
    if args.json:
        print(json.dumps({k: v for k, v in result.items() if k != "context"}, indent=2, ensure_ascii=False))
    else:
        print(result["answer"])
