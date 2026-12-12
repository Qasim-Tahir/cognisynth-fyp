"""
model_cache (bge-m3 vectors and reranker scores on disk) and its users: kg_v2's cached, background embedding,
summarize_v2's cached reranking and early reranking during the fact list, qa_engine_v2's early reranking during
the plan call. No model is loaded: the "models" are counting fakes.
"""

from __future__ import annotations

import threading
import time
import types
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

import kg_v2
import model_cache
import qa_engine_v2 as qa
import summarize_v2 as sv2
from tests.fixtures.fakes import FakeEmbedder, FakeReranker, StubLLM


def vectors(texts: list[str]) -> np.ndarray:
    return np.stack([np.full(4, len(t), dtype=np.float32) + np.arange(4, dtype=np.float32) for t in texts])


class Counting:
    """compute() for ModelCache that records what it was asked for."""

    def __init__(self, fn):
        self.fn, self.asked = fn, []

    def __call__(self, todo):
        self.asked.append(list(todo))
        return self.fn(todo)


# ─────────────────────────────────────────────
# settings
# ─────────────────────────────────────────────
def test_mode_and_directory_come_from_the_environment():
    assert model_cache.cache_mode({}) == "on" and model_cache.cache_mode({"V2_MODEL_CACHE": " Refresh "}) == "refresh"
    with pytest.raises(SystemExit, match="V2_MODEL_CACHE must be one of"):
        model_cache.cache_mode({"V2_MODEL_CACHE": "sometimes"})
    assert model_cache.cache_dir({}) == Path("scratch/cache/models")
    assert model_cache.cache_dir({"V2_MODEL_CACHE_DIR": "/tmp/x"}) == Path("/tmp/x")


def test_model_identity_names_the_snapshot_it_was_loaded_from():
    snap = "/hf/hub/models--BAAI--bge-reranker-v2-m3/snapshots/abc123"
    cross = types.SimpleNamespace(model=types.SimpleNamespace(config=types.SimpleNamespace(_name_or_path=snap)))
    assert model_cache.model_identity("BAAI/bge-reranker-v2-m3", cross) == "BAAI/bge-reranker-v2-m3@abc123"
    st = [types.SimpleNamespace(auto_model=types.SimpleNamespace(config=types.SimpleNamespace(_name_or_path=snap)))]
    assert model_cache.model_identity("m", st) == "m@abc123"
    local = types.SimpleNamespace(config=types.SimpleNamespace(_name_or_path="models/BAAI_bge-m3"))
    assert model_cache.model_identity("m", local) == "m"
    assert model_cache.model_identity("m", None) == model_cache.model_identity("m", FakeReranker()) == "m"


# ─────────────────────────────────────────────
# embeddings
# ─────────────────────────────────────────────
def test_embeddings_are_computed_once_and_read_back_exactly(tmp_path):
    compute = Counting(vectors)
    first = model_cache.ModelCache(tmp_path, "on").embed("m", ["a", "bb", "a"], compute)
    assert compute.asked == [["a", "bb", "a"]]
    cache = model_cache.ModelCache(tmp_path, "on")  # a new process
    again = cache.embed("m", ["bb", "a", "ccc"], compute)
    assert compute.asked[1] == ["ccc"]  # only the new text
    assert np.array_equal(again[0], first[1]) and np.array_equal(again[1], first[0]) and again.dtype == np.float32
    assert cache.stats["embed_hits"] == 2 and cache.stats["embed_misses"] == 1


def test_embedding_keys_change_with_the_model_and_the_libraries(tmp_path):
    compute = Counting(vectors)
    model_cache.ModelCache(tmp_path, "on").embed("m@1", ["a"], compute)
    model_cache.ModelCache(tmp_path, "on").embed("m@2", ["a"], compute)
    other = model_cache.ModelCache(tmp_path, "on")
    other.versions = {**other.versions, "torch": "99.0"}
    other.embed("m@1", ["a"], compute)
    assert compute.asked == [["a"], ["a"], ["a"]]


def test_refresh_recomputes_and_off_neither_reads_nor_writes(tmp_path):
    compute = Counting(vectors)
    model_cache.ModelCache(tmp_path, "on").embed("m", ["a"], compute)
    model_cache.ModelCache(tmp_path, "refresh").embed("m", ["a"], compute)
    assert len(compute.asked) == 2
    off = tmp_path / "off"
    model_cache.ModelCache(off, "off").embed("m", ["a"], compute)
    model_cache.ModelCache(off, "off").scores("r", 512, "q", ["p"], lambda todo: [0.5] * len(todo))
    assert not off.exists() and len(compute.asked) == 3


def test_a_damaged_embedding_entry_is_recomputed(tmp_path):
    compute = Counting(vectors)
    model_cache.ModelCache(tmp_path, "on").embed("m", ["a"], compute)
    (entry,) = (tmp_path / "embed").rglob("*.npy")
    entry.write_bytes(b"not numpy")
    out = model_cache.ModelCache(tmp_path, "on").embed("m", ["a"], compute)
    assert len(compute.asked) == 2 and np.array_equal(out[0], vectors(["a"])[0])


# ─────────────────────────────────────────────
# reranker scores
# ─────────────────────────────────────────────
def test_scores_keep_the_passage_order_and_score_each_new_passage_once(tmp_path):
    compute = Counting(lambda todo: [len(p) / 10 for p in todo])
    cache = model_cache.ModelCache(tmp_path, "on")
    assert cache.scores("r", 512, "q", ["aaa", "b", "aaa"], compute) == [0.3, 0.1, 0.3]
    assert compute.asked == [["aaa", "b"]]
    assert model_cache.ModelCache(tmp_path, "on").scores("r", 512, "q", ["b", "cc"], compute) == [0.1, 0.2]
    assert compute.asked[1] == ["cc"]
    # another question, model or max length is another score
    model_cache.ModelCache(tmp_path, "on").scores("r", 256, "q", ["b"], compute)
    model_cache.ModelCache(tmp_path, "on").scores("r", 512, "q2", ["b"], compute)
    assert compute.asked[2:] == [["b"], ["b"]]


def test_two_writers_of_one_question_keep_each_others_scores(tmp_path):
    a, b = model_cache.ModelCache(tmp_path, "on"), model_cache.ModelCache(tmp_path, "on")
    a.scores("r", 512, "q", ["x"], lambda todo: [1.0])
    b.scores("r", 512, "q", ["y"], lambda todo: [2.0])
    compute = Counting(lambda todo: [9.0] * len(todo))
    assert model_cache.ModelCache(tmp_path, "on").scores("r", 512, "q", ["x", "y"], compute) == [1.0, 2.0]
    assert compute.asked == []


def test_a_float32_score_round_trips_exactly(tmp_path):
    s = float(np.float32(0.123456789))
    model_cache.ModelCache(tmp_path, "on").scores("r", 512, "q", ["p"], lambda todo: [s])
    assert model_cache.ModelCache(tmp_path, "on").scores("r", 512, "q", ["p"], lambda todo: [0.0]) == [s]


def test_off_still_reuses_a_score_within_the_process(tmp_path):
    compute = Counting(lambda todo: [0.5] * len(todo))
    cache = model_cache.ModelCache(tmp_path, "off")
    cache.scores("r", 512, "q", ["p"], compute)
    cache.scores("r", 512, "q", ["p"], compute)
    assert compute.asked == [["p"]]


# ─────────────────────────────────────────────
# kg_v2: cached embeddings, background jobs
# ─────────────────────────────────────────────
class CountingST(FakeEmbedder):
    instances: ClassVar[list[CountingST]] = []

    def __init__(self, name):
        super().__init__(dim=kg_v2.EMBED_DIM)
        CountingST.instances.append(self)


def _chunk(i: int) -> kg_v2.Chunk:
    return kg_v2.Chunk(
        id=f"c{i}",
        order=i,
        text=f"chunk number {i} text",
        section_id="s",
        section="S",
        section_path=["S"],
        role="introduction",
        type="text",
        pages=[1],
        refs=[f"#/texts/{i}"],
    )


def test_embed_chunks_encodes_one_chunk_per_pass_and_reuses_vectors(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(
        __import__("sys").modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=CountingST)
    )
    CountingST.instances.clear()
    cache = model_cache.ModelCache(tmp_path / "cache", "on")
    first = kg_v2.embed_chunks([_chunk(0), _chunk(1)], "T", cache=cache)
    assert CountingST.instances[0].calls == [["T | S\nchunk number 0 text", "T | S\nchunk number 1 text"]]
    second = kg_v2.embed_chunks([_chunk(1), _chunk(2)], "T", cache=model_cache.ModelCache(tmp_path / "cache", "on"))
    assert CountingST.instances[1].calls == [["T | S\nchunk number 2 text"]]
    assert second[0] == first[1] and all(isinstance(v, list) for v in second)


def test_embed_chunks_asks_the_model_for_batches_of_one(monkeypatch, tmp_path):
    seen = {}

    class ST(CountingST):
        def encode(self, texts, batch_size=16, **kw):
            seen["batch_size"] = batch_size
            return super().encode(texts, **kw)

    monkeypatch.setitem(
        __import__("sys").modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=ST)
    )
    monkeypatch.chdir(tmp_path)
    kg_v2.embed_chunks([_chunk(0)], "T", cache=model_cache.ModelCache(tmp_path, "off"))
    assert seen["batch_size"] == 1


def test_background_runs_jobs_in_order_off_the_main_thread_and_hands_back_errors():
    bg = kg_v2.Background()
    order: list[str] = []
    gate = threading.Event()

    def first():
        gate.wait(5)
        order.append("first")
        return threading.current_thread().name

    a, b = bg.submit(first), bg.submit(lambda: order.append("second") or 2)
    gate.set()
    assert a.result(5) == "kg-local-models" and b.result(5) == 2 and order == ["first", "second"]
    c = bg.submit(lambda: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        c.result(5)
    assert bg.submit(lambda: "still alive").result(5) == "still alive"


# ─────────────────────────────────────────────
# summarize_v2: cached reranking
# ─────────────────────────────────────────────
def test_cross_scores_read_the_cache_and_ask_for_batches_of_one(tmp_path):
    asked: list[int] = []

    class Rr(FakeReranker):
        def predict(self, pairs, batch_size=4, **kw):
            asked.append(batch_size)
            return super().predict(pairs, batch_size=batch_size, **kw)

    models = types.SimpleNamespace(
        reranker=Rr({"alpha": 0.9}), cache=model_cache.ModelCache(tmp_path, "on"), reranker_id="r"
    )
    assert sv2.cross_scores(models, "q", ["alpha", "beta q"]) == pytest.approx([0.9, 1.0])
    assert sv2.cross_scores(models, "q", ["beta q", "alpha"]) == pytest.approx([1.0, 0.9])
    assert len(models.reranker.calls) == 1 and asked == [1]
    # a stand-in without a cache is called directly
    plain = types.SimpleNamespace(reranker=Rr({"alpha": 0.9}))
    assert sv2.cross_scores(plain, "q", ["alpha"]) == pytest.approx([0.9]) and len(plain.reranker.calls) == 1


def test_retrieve_ranks_the_same_with_and_without_the_cache(tmp_path):
    chunks = [
        sv2.ChunkRec(
            id=f"c{i}",
            order=i,
            text=f"accuracy {i} results table value {i * 7}",
            section="4 Results",
            section_path="4 Results",
            role="experiments",
            type="text",
            pages=[i],
            figure_type="",
        )
        for i in range(30)
    ]
    corpus = sv2.Corpus(title="FooNet", chunks=chunks, by_id={c.id: c for c in chunks})
    corpus.bm25 = sv2.BM25([c.text for c in chunks])
    table = {f"accuracy {i} ": i / 40 for i in range(30)}
    plain = types.SimpleNamespace(encoder=None, reranker=FakeReranker(table), embed=lambda t: None)
    cached = types.SimpleNamespace(
        encoder=None,
        reranker=FakeReranker(table),
        embed=lambda t: None,
        cache=model_cache.ModelCache(tmp_path, "on"),
        reranker_id="r",
    )
    q = sv2.SUMMARY_SCHEMA["results"]
    want = [c["id"] for c in sv2.retrieve("results", q, corpus, plain)]
    assert [c["id"] for c in sv2.retrieve("results", q, corpus, cached)] == want
    assert [c["id"] for c in sv2.retrieve("results", q, corpus, cached)] == want  # all from the cache
    assert len(cached.reranker.calls) == 1


# ─────────────────────────────────────────────
# qa_engine_v2: reranking while the plan call runs
# ─────────────────────────────────────────────
def hit(cid: str, text: str, score: float) -> dict:
    return {"id": cid, "text": text, "section": "Results", "page": 1, "type": "text", "score": score}


HITS = [hit(f"c{i}", f"FooNet passage {i}", 1.0 - i / 50) for i in range(10)]


def chat_engine(tmp_path, *, cache: bool, plan_delay: float = 0.0) -> qa.QAEngine:
    eng = qa.QAEngine.__new__(qa.QAEngine)
    plan = qa.QueryPlan(entities=["FooNet"], hypothetical_answer="FooNet scores high.")

    def planned(prompt, images):
        time.sleep(plan_delay)
        return plan

    eng.llm = StubLLM({"QueryPlan": planned, "text": "FooNet is described [C1].", "Verdicts": qa.Verdicts(verdicts=[])})
    eng.reranker = FakeReranker({"passage 7": 0.9, "passage 2": 0.8})
    eng.driver = None
    eng.encoder = FakeEmbedder(dim=8)
    eng.vector_search_with_vector = lambda vec, top_k=20: [dict(h) for h in HITS][:top_k]
    eng.get_graph_neighborhood = lambda ents: []
    eng.chunk_texts = lambda ids: {}
    if cache:
        from concurrent.futures import ThreadPoolExecutor

        eng.cache = model_cache.ModelCache(tmp_path, "on")
        eng.reranker_id = "r"
        eng._background = ThreadPoolExecutor(max_workers=1)
    return eng


def test_raw_hits_stops_scoring_when_told(tmp_path):
    eng = chat_engine(tmp_path, cache=True)
    stop = threading.Event()
    stop.set()
    vector, hits = eng.raw_hits("q", qa.QAConfig(), stop)
    assert len(hits) == len(HITS) and eng.reranker.calls == [] and len(vector) == 8
    vector, hits = eng.raw_hits("q", qa.QAConfig(), threading.Event())
    assert len(eng.reranker.calls) == len(HITS)  # one pair per call, best vector score first
    assert eng.reranker.calls[0][0][1] == "Results: FooNet passage 0"


def test_chat_reranks_the_same_pool_when_reranking_starts_early(tmp_path):
    config = qa.QAConfig(results_routing=False)
    ask = dict(return_full=True, return_diagnostics=True, config=config)
    plain = chat_engine(tmp_path / "a", cache=False).answer_question("What does FooNet score?", **ask)
    early = chat_engine(tmp_path / "b", cache=True, plan_delay=0.2)
    got = early.answer_question("What does FooNet score?", **ask)
    for key in ("rerank_input", "rerank_order"):
        assert got["diagnostics"][key] == plain["diagnostics"][key]
    assert got["answer"] == plain["answer"]
    scored = [p for call in early.reranker.calls for _, p in call]
    assert len(scored) == len(set(scored))  # no pair scored twice
