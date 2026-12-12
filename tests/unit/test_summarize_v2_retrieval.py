"""
summarize_v2 retrieval (stage 3) with bge-m3 and the reranker replaced by fakes:
dense preparation, top-k caps, score thresholds, hybrid dense + BM25 + role fusion (RRF),
budget packing, empty results, corpus loading and the graph queries.
"""

from __future__ import annotations

import numpy as np
import pytest

import summarize_v2 as sv2
from tests.fixtures.fakes import FakeEmbedder, FakeModels, FakeReranker, cypher_calls, neo4j_mock


def rec(
    i: int,
    text: str,
    role: str = "results",
    ctype: str = "text",
    section: str = "4 Results",
    figure_type: str = "",
    embedding=None,
) -> sv2.ChunkRec:
    return sv2.ChunkRec(
        id=f"c{i}",
        order=i,
        text=text,
        section=section,
        section_path=section,
        role=role,
        type=ctype,
        pages=[i + 1],
        figure_type=figure_type,
        embedding=embedding,
    )


def corpus_of(chunks: list[sv2.ChunkRec], embed: FakeEmbedder | None = None) -> sv2.Corpus:
    c = sv2.Corpus(title="FooNet", chunks=chunks, by_id={x.id: x for x in chunks})
    c.bm25 = sv2.BM25([x.text for x in chunks])
    if embed is not None:
        c.emb = np.asarray(embed.encode([x.text for x in chunks]), dtype=np.float32)
    return c


# ─────────────────────────────────────────────
# Primitives
# ─────────────────────────────────────────────
def test_tokenize_keeps_versions_and_hyphenated_names():
    assert sv2.tokenize("GPT-4 hits 97.3% on Fox-Bench") == ["gpt-4", "hits", "97.3", "on", "fox-bench"]


def test_bm25_ranks_exact_term_matches_and_scores_zero_without_overlap():
    bm = sv2.BM25(["FooNet precision 97.3 OmniDocBench", "limitations future work", "training data"])
    s = bm.scores("FooNet precision")
    assert int(s.argmax()) == 0 and s[1] == 0 and s[2] == 0 and s.dtype == np.float32


def test_bm25_on_an_empty_corpus_and_empty_documents():
    assert sv2.BM25([]).scores("anything").shape == (0,)
    assert list(sv2.BM25(["", ""]).scores("word")) == [0.0, 0.0]  # no division by zero


@pytest.mark.parametrize(
    ("lists", "first"),
    [
        ([[0, 1], [1, 2]], 1),  # in two lists beats first place in one
        ([[2], [2], [0, 1]], 2),
        ([[5, 4, 3]], 5),
    ],
)
def test_rrf_rewards_agreement_between_lists(lists, first):
    assert sv2.rrf(lists)[0][0] == first


def test_rrf_of_nothing_is_empty():
    assert sv2.rrf([]) == [] and sv2.rrf([[], []]) == []


def test_jaccard():
    assert sv2._jaccard("a b c", "a b c") == 1.0 and sv2._jaccard("a b", "c d") == 0.0
    assert sv2._jaccard("", "") == 0.0


# ─────────────────────────────────────────────
# Dense preparation with a fake bge-m3
# ─────────────────────────────────────────────
def test_prepare_dense_uses_stored_vectors_of_the_right_dimension():
    emb = FakeEmbedder(dim=8)
    chunks = [rec(i, f"text {i}", embedding=np.full(8, i + 1.0, dtype=np.float32)) for i in range(3)]
    corpus = corpus_of(chunks)
    sv2.prepare_dense(corpus, FakeModels(encoder=emb))
    assert emb.calls == []  # nothing re-embedded
    assert np.allclose(np.linalg.norm(corpus.emb, axis=1), 1.0)


def test_prepare_dense_re_embeds_when_stored_vectors_are_missing_or_384d():
    emb = FakeEmbedder(dim=1024)
    chunks = [rec(0, "a", embedding=np.zeros(384, dtype=np.float32)), rec(1, "b", embedding=None)]
    corpus = corpus_of(chunks)
    sv2.prepare_dense(corpus, FakeModels(encoder=emb))
    assert emb.calls == [["4 Results\na", "4 Results\nb"]] and corpus.emb.shape == (2, 1024)


def test_prepare_dense_without_an_encoder_leaves_dense_retrieval_off():
    corpus = corpus_of([rec(0, "a")])
    sv2.prepare_dense(corpus, FakeModels(encoder=None))
    assert corpus.emb is None


# ─────────────────────────────────────────────
# retrieve(): top-k, thresholds, hybrid fusion, packing
# ─────────────────────────────────────────────
def test_retrieve_returns_nothing_for_an_empty_corpus():
    assert sv2.retrieve("results", sv2.SUMMARY_SCHEMA["results"], corpus_of([]), FakeModels()) == []


def test_retrieve_returns_nothing_when_only_references_and_figures_exist():
    chunks = [
        rec(0, "[1] Some citation 2020.", role="references"),
        rec(1, "Bars.", ctype="picture"),
        rec(2, "Thanks.", role="acknowledgments"),
    ]
    assert sv2.retrieve("results", sv2.SUMMARY_SCHEMA["results"], corpus_of(chunks), FakeModels()) == []


def test_retrieve_skips_chunks_with_no_signal_in_any_list():
    # role "other", no shared words, embedding orthogonal → in no candidate list
    emb = FakeEmbedder()
    chunks = [
        rec(0, "FooNet achieves accuracy precision results outperforms state-of-the-art"),
        rec(1, "zzzz qqqq", role="other"),
    ]
    got = sv2.retrieve("results", sv2.SUMMARY_SCHEMA["results"], corpus_of(chunks, emb), FakeModels(emb))
    assert [g["id"] for g in got] == ["c0"]


def test_retrieve_fuses_dense_only_bm25_only_and_role_hits():
    emb = FakeEmbedder()
    q_words = "What training procedure datasets experimental setup were used"
    chunks = [
        rec(0, q_words, role="other"),  # dense + lexical
        rec(1, "epochs learning rate batch size optimizer AdamW", role="other"),  # BM25 (field query)
        rec(2, "Unrelated words here entirely.", role="training"),  # role list only
        rec(3, "nothing in common at all", role="other"),
    ]
    got = {
        g["id"]
        for g in sv2.retrieve("training", sv2.SUMMARY_SCHEMA["training"], corpus_of(chunks, emb), FakeModels(emb))
    }
    assert {"c0", "c1", "c2"} <= got and "c3" not in got


def test_retrieve_caps_at_max_chunks_and_returns_document_order():
    # distinct vocabularies, so the near-duplicate filter (Jaccard > 0.6) keeps them all
    chunks = [rec(i, "results accuracy " + " ".join(f"t{i}w{j}" for j in range(8))) for i in range(30)]
    got = sv2.retrieve("results", sv2.SUMMARY_SCHEMA["results"], corpus_of(chunks), FakeModels())
    assert len(got) == sv2.MAX_CHUNKS
    orders = [int(g["id"][1:]) for g in got]
    assert orders == sorted(orders)


def test_retrieve_packs_to_the_character_budget_but_never_returns_nothing():
    big = "results accuracy outperforms " + "x " * (sv2.NUMERIC_CHUNK_BUDGET // 2)
    chunks = [rec(0, big), rec(1, "results accuracy outperforms small chunk")]
    got = sv2.retrieve(
        "results",
        sv2.SUMMARY_SCHEMA["results"],
        corpus_of(chunks),
        FakeModels(reranker=FakeReranker({"x x": 0.9, "small": 0.1})),
    )
    ids = [g["id"] for g in got]
    assert ids[0] == "c0" or "c0" in ids  # an oversized first chunk is still admitted
    assert sum(len(g["text"]) for g in got) <= len(big) + len("results accuracy outperforms small chunk")
    small_budget = [rec(i, "accuracy results " + "y" * 1500 + f" {i}") for i in range(10)]
    got = sv2.retrieve("results", sv2.SUMMARY_SCHEMA["results"], corpus_of(small_budget), FakeModels())
    assert sum(len(g["text"]) for g in got) <= sv2.NUMERIC_CHUNK_BUDGET


def test_retrieve_drops_near_duplicates():
    t = "FooNet reaches 97.3 precision results on OmniDocBench outperforming baselines"
    chunks = [rec(0, t), rec(1, t + " indeed"), rec(2, "results accuracy something different entirely")]
    got = [g["id"] for g in sv2.retrieve("results", sv2.SUMMARY_SCHEMA["results"], corpus_of(chunks), FakeModels())]
    assert not ("c0" in got and "c1" in got)


def test_reranker_scores_decide_the_order_and_are_reported():
    chunks = [rec(i, f"results accuracy {i}") for i in range(4)]
    rr = FakeReranker({"accuracy 2": 0.99, "accuracy 0": 0.5, "accuracy 1": 0.1, "accuracy 3": 0.05})
    got = sv2.retrieve("results", sv2.SUMMARY_SCHEMA["results"], corpus_of(chunks), FakeModels(reranker=rr))
    assert {g["id"]: g["rerank_score"] for g in got}["c2"] == pytest.approx(0.99)
    # every candidate went to the cross-encoder as "section: passage"
    assert all(p.startswith("4 Results: ") for _, p in rr.calls[0])
    assert len(rr.calls[0]) <= sv2.RERANK_POOL + 4


def test_appendix_chunks_sink_unless_the_field_asks_for_them():
    chunks = [rec(i, f"conclusion we demonstrate proof {i}", role="appendix", section="B Proofs") for i in range(9)]
    chunks.append(rec(9, "In conclusion we demonstrate FooNet.", role="conclusion", section="7 Conclusion"))
    rr = FakeReranker({"proof": 0.9, "FooNet": 0.01})
    got = sv2.retrieve("conclusion", sv2.SUMMARY_SCHEMA["conclusion"], corpus_of(chunks), FakeModels(reranker=rr))
    assert "c9" in [g["id"] for g in got]


# ─────────────────────────────────────────────
# retrieve(trace=...): the candidate funnel
# ─────────────────────────────────────────────
def _traced(field: str, chunks, models):
    trace: list[dict] = []
    got = sv2.retrieve(field, sv2.SUMMARY_SCHEMA[field], corpus_of(chunks), models, trace)
    return got, trace


def test_trace_does_not_change_what_retrieve_returns():
    chunks = [rec(i, f"results accuracy {i}") for i in range(12)]
    rr = lambda: FakeModels(reranker=FakeReranker({"accuracy 3": 0.9}))  # noqa: E731
    got, trace = _traced("results", chunks, rr())
    assert got == sv2.retrieve("results", sv2.SUMMARY_SCHEMA["results"], corpus_of(chunks), rr())
    assert trace and sv2.retrieve("results", "q", corpus_of([]), FakeModels(), []) == []


def test_trace_marks_chosen_and_max_chunks_in_ranked_order():
    # distinct vocabularies, so the near-duplicate filter keeps them all
    chunks = [rec(i, "results accuracy " + " ".join(f"t{i}w{j}" for j in range(8))) for i in range(30)]
    table = {f"t{i}w0 ": 1.0 - i / 100 for i in range(30)}  # c0 best … c29 worst
    got, trace = _traced("results", chunks, FakeModels(reranker=FakeReranker(table)))
    ids = [t["id"] for t in trace]
    assert len(ids) == len(set(ids)) and sv2.MAX_CHUNKS < len(ids) <= sv2.RERANK_POOL
    chosen = [t["id"] for t in trace if t["status"] == "chosen"]
    assert sorted(chosen) == sorted(g["id"] for g in got) and len(chosen) == sv2.MAX_CHUNKS
    # final ranked order = by rerank score; everything after the 7th chosen was never reached
    scores = [t["rerank_score"] for t in trace]
    assert scores == sorted(scores, reverse=True)
    assert [t["status"] for t in trace[sv2.MAX_CHUNKS :]] == ["max_chunks"] * (len(trace) - sv2.MAX_CHUNKS)
    assert all(t["rrf_rank"] is not None and t["rrf_score"] > 0 and t["anchor"] is False for t in trace)
    assert sorted(t["rrf_rank"] for t in trace) == list(range(1, len(trace) + 1))


def test_trace_marks_near_duplicates_and_budget_skips():
    t = "FooNet reaches 97.3 precision results on OmniDocBench outperforming baselines"
    chunks = [
        rec(0, t),
        rec(1, t + " indeed"),  # Jaccard > 0.6 with c0
        rec(2, "results accuracy " + "a" * 5000),
        rec(3, "results accuracy " + "b" * 5000),  # does not fit after c2
        rec(4, "results accuracy small chunk"),
    ]
    rr = FakeReranker(
        {
            t + " indeed": 0.8,
            "FooNet reaches 97.3 precision results on OmniDocBench outperforming baselines": 0.9,
            "a" * 20: 0.7,
            "b" * 20: 0.6,
            "small": 0.5,
        }
    )
    got, trace = _traced("results", chunks, FakeModels(reranker=rr))
    status = {x["id"]: x["status"] for x in trace}
    assert status == {"c0": "chosen", "c1": "near_duplicate", "c2": "chosen", "c3": "budget", "c4": "chosen"}
    assert sorted(g["id"] for g in got) == ["c0", "c2", "c4"]
    assert [x["id"] for x in trace] == ["c0", "c1", "c2", "c3", "c4"]


def test_trace_records_an_anchor_that_only_entered_by_role(monkeypatch):
    monkeypatch.setattr(sv2, "RERANK_POOL", 1)
    chunks = [
        rec(0, "existing methods suffer from limitations challenge motivation research gap", role="other"),
        rec(1, "zzzz qqqq", role="introduction", section="1 Introduction"),
    ]
    got, trace = _traced("problem", chunks, FakeModels(reranker=FakeReranker({"zzzz": 0.2, "existing": 0.9})))
    by_id = {t["id"]: t for t in trace}
    assert by_id["c1"]["anchor"] is True and by_id["c1"]["rrf_rank"] is None and by_id["c1"]["rrf_score"] is None
    assert by_id["c0"]["anchor"] is False and by_id["c0"]["rrf_rank"] == 1
    assert trace[0]["id"] == "c1"  # the anchor section goes first
    assert {g["id"] for g in got} == {"c0", "c1"}


def test_trace_without_a_reranker_has_null_rerank_scores():
    chunks = [rec(i, f"results accuracy {i}") for i in range(4)]
    _, trace = _traced("results", chunks, FakeModels(reranker=None))
    assert trace and all(t["rerank_score"] is None for t in trace)
    assert all(isinstance(t["rrf_score"], float) for t in trace)
    _, reranked = _traced("results", chunks, FakeModels(reranker=FakeReranker()))
    assert all(isinstance(t["rerank_score"], float) for t in reranked)


def test_corpus_debug_lists_every_chunk_with_its_text():
    chunks = [rec(0, "a"), rec(1, "b", role="references", ctype="picture", section="Refs")]
    assert sv2.corpus_debug(corpus_of(chunks)) == [
        {"id": "c0", "section": "4 Results", "page": "p.1", "type": "text", "role": "results", "text": "a"},
        {"id": "c1", "section": "Refs", "page": "p.2", "type": "picture", "role": "references", "text": "b"},
    ]


# ─────────────────────────────────────────────
# Figures
# ─────────────────────────────────────────────
def test_retrieve_figures_filters_by_type_and_ranks():
    chunks = [
        rec(0, "accuracy bars FooNet", ctype="picture", figure_type="RESULT_CHART"),
        rec(1, "encoder boxes", ctype="picture", figure_type="ARCHITECTURE_DIAGRAM"),
        rec(2, "results bars accuracy precision", ctype="picture", figure_type="RESULT_CHART"),
        rec(3, "text", ctype="text"),
    ]
    corpus = corpus_of(chunks)
    got = sv2.retrieve_figures("results", "accuracy precision results", corpus, FakeModels(), k=2)
    assert [g["id"] for g in got] == ["c2", "c0"] and all(g["type"] == "RESULT_CHART" for g in got)
    rr = FakeReranker({"accuracy bars FooNet": 0.9})
    got = sv2.retrieve_figures("results", "q", corpus, FakeModels(reranker=rr), k=1)
    assert [g["id"] for g in got] == ["c0"]
    assert sv2.retrieve_figures("conclusion", "q", corpus, FakeModels()) == []  # no figure types


@pytest.mark.parametrize("rerank", [True, False])
def test_figure_trace_records_the_complete_eligible_pool_without_extra_inference(rerank):
    chunks = [rec(i, f"accuracy chart {i}", ctype="picture", figure_type="RESULT_CHART") for i in range(4)]
    chunks += [rec(4, "excluded diagram", ctype="picture", figure_type="ARCHITECTURE_DIAGRAM")]
    corpus = corpus_of(chunks)
    models = FakeModels(reranker=FakeReranker({"chart 3": 0.9, "chart 1": 0.8}) if rerank else None)
    trace: list[dict] = []
    expected = sv2.retrieve_figures("results", "accuracy", corpus, models)
    calls = []
    if rerank:
        predict = models.reranker.predict

        def record(pairs, **kwargs):
            calls.append(pairs)
            return predict(pairs, **kwargs)

        models.reranker.predict = record
    got = sv2.retrieve_figures("results", "accuracy", corpus, models, trace=trace)
    assert got == expected
    assert {t["id"] for t in trace} == {"c0", "c1", "c2", "c3"}
    assert [t["id"] for t in trace if t["status"] == "chosen"] == [f["id"] for f in got]
    assert [t["status"] for t in trace] == ["chosen", "chosen", "max_figures", "max_figures"]
    assert all(isinstance(t["rerank_score" if rerank else "bm25_score"], float) for t in trace)
    assert all(t["bm25_score" if rerank else "rerank_score"] is None for t in trace)
    assert len(calls) == int(rerank)
    assert sv2.retrieve_figures("conclusion", "accuracy", corpus, models, trace=[]) == []
    zero: list[dict] = []
    assert sv2.retrieve_figures("results", "accuracy", corpus, models, k=0, trace=zero) == []
    assert all(t["status"] == "max_figures" for t in zero)


# ─────────────────────────────────────────────
# Corpus loading and graph queries (mocked Neo4j)
# ─────────────────────────────────────────────
def test_load_corpus_normalises_rows_from_v1_and_v2_graphs():
    rows = [
        {
            "id": "chunk_00002",
            "ord": None,
            "text": "Late text",
            "section": "5 Conclusion",
            "path": None,
            "role": None,
            "type": None,
            "page": 9,
            "pages": None,
            "ftype": None,
            "emb": None,
        },
        {
            "id": "chunk_00000",
            "ord": 0,
            "text": "[RESULT_CHART] Bars [KV: a=1]",
            "section": "4 Results",
            "path": "4 Results",
            "role": "results",
            "type": "picture",
            "page": 3,
            "pages": [3, 4],
            "ftype": None,
            "emb": [0.1, 0.2],
        },
        {
            "id": "chunk_00001",
            "ord": 1,
            "text": "   ",
            "section": "x",
            "path": "x",
            "role": "x",
            "type": "text",
            "page": 1,
            "pages": [1],
            "ftype": "",
            "emb": None,
        },
    ]
    driver, _ = neo4j_mock(lambda q, p: rows if "MATCH (c:Chunk)" in q else [{"t": "FooNet"}])
    corpus = sv2.load_corpus(driver)
    assert corpus.title == "FooNet" and [c.id for c in corpus.chunks] == ["chunk_00000", "chunk_00002"]
    pic, late = corpus.chunks
    assert pic.figure_type == "RESULT_CHART" and "[KV:" not in pic.text and pic.pages == [3, 4]
    assert pic.embedding.dtype == np.float32
    assert late.order == 2 and late.role == "conclusion" and late.type == "text" and late.pages == [9]
    assert late.section_path == "5 Conclusion" and late.page_label == "p.9"
    assert corpus.bm25 is not None and corpus.by_id["chunk_00002"] is late


def test_load_corpus_without_a_paper_node_has_an_empty_title():
    driver, _ = neo4j_mock(lambda q, p: [])
    assert sv2.load_corpus(driver).title == ""


def test_detect_primary_prefers_the_model_named_in_the_title():
    rows = [
        {"name": "GPT-4", "aliases": [], "mentions": 50, "degree": 40},
        {"name": "FooNet", "aliases": ["Foo-Net"], "mentions": 5, "degree": 3},
    ]
    driver, session = neo4j_mock(lambda q, p: rows)
    corpus = corpus_of([rec(0, "We present FooNet.", role="abstract")])
    corpus.title = "FooNet: Fast Parsing"
    assert sv2.detect_primary(driver, corpus) == "FooNet"
    q, _ = cypher_calls(session)[0]
    assert q.startswith("MATCH (e:Entity {type: 'MODEL'})")


def test_detect_primary_with_no_models_is_empty():
    driver, _ = neo4j_mock(lambda q, p: [])
    assert sv2.detect_primary(driver, corpus_of([])) == ""


# The proposed method: a technique the title names before its colon ("LoRA: Low-Rank Adaptation …"),
# which detect_primary (models only) cannot return; the model it is applied to wins there instead.
PROPOSED_ROWS = [
    {"name": "GPT-9", "aliases": [], "type": "MODEL", "mentions": 52},
    {"name": "FooLA", "aliases": ["Foo Adaptation"], "type": "TECHNIQUE", "mentions": 140},
    {"name": "attention", "aliases": [], "type": "TECHNIQUE", "mentions": 59},
]


@pytest.mark.parametrize(
    "title, expected",
    [
        ("FOOLA: FOO ADAPTATION OF LARGE LANGUAGE MODELS", "FooLA"),  # case-insensitive, technique
        ("Foo Adaptation: Cheap Fine-Tuning", "FooLA"),  # an alias names it
        ("GPT-9 (Generative Pre-trained Nine): A Model", "GPT-9"),  # expansion in parentheses ignored
        ("Attention Is All You Need", ""),  # no "<name>:" head
        ("Attention for all: a study", ""),  # head is not exactly an entity
        ("", ""),
    ],
)
def test_proposed_from_rows_takes_the_entity_the_title_head_names(title, expected):
    assert sv2.proposed_from_rows(PROPOSED_ROWS, title) == expected


def test_proposed_from_rows_ignores_datasets_and_prefers_a_model_on_ties():
    rows = [
        {"name": "Bench2X", "aliases": [], "type": "DATASET", "mentions": 99},
        {"name": "FooNet", "aliases": [], "type": "TECHNIQUE", "mentions": 50},
        {"name": "FooNet", "aliases": [], "type": "MODEL", "mentions": 3},
    ]
    assert sv2.proposed_from_rows(rows, "BENCH2X: A Benchmark") == ""
    assert sv2.proposed_from_rows(rows, "FooNet: Fast Parsing") == "FooNet"


def test_detect_proposed_reads_models_and_techniques_from_neo4j():
    driver, session = neo4j_mock(lambda q, p: PROPOSED_ROWS)
    corpus = corpus_of([])
    corpus.title = "FooLA: Foo Adaptation"
    assert sv2.detect_proposed(driver, corpus) == "FooLA"
    q, _ = cypher_calls(session)[0]
    assert "e.type IN ['MODEL', 'TECHNIQUE']" in q


def test_comparison_tables_group_by_metric_dataset_setting_and_respect_direction():
    rows = [
        {
            "model": "FooNet",
            "metric": "edit distance",
            "dataset": "Fox",
            "setting": "",
            "value": "0.05",
            "hib": "no",
            "ev": 1,
            "pages": [4],
        },
        {
            "model": "BarNet",
            "metric": "edit distance",
            "dataset": "Fox",
            "setting": "",
            "value": "0.02",
            "hib": "unknown",
            "ev": 1,
            "pages": [4],
        },
        {
            "model": "BazNet",
            "metric": "edit distance",
            "dataset": "Fox",
            "setting": "",
            "value": "n/a",
            "hib": "unknown",
            "ev": 1,
            "pages": [],
        },
        {
            "model": "BarNet",
            "metric": "BLEU",
            "dataset": "",
            "setting": "",
            "value": "30",
            "hib": "yes",
            "ev": 1,
            "pages": [],
        },  # primary absent → no group
    ]
    driver, _ = neo4j_mock(lambda q, p: rows)
    rows[0]["chunks"], rows[1]["chunks"] = ["chunk_00008"], ["chunk_00008", "chunk_00009"]
    (line,) = sv2.comparison_tables(driver, "FooNet")
    assert line.startswith("edit distance on Fox (lower is better) (p.4): BarNet: 0.02 | **FooNet: 0.05** | BazNet")
    assert line.chunks == ("chunk_00008", "chunk_00009")


def test_comparison_tables_rank_scientific_notation_by_magnitude():
    rows = [
        {"model": m, "metric": "Training Cost", "dataset": "", "setting": "FLOPs", "value": v, "hib": "no", "pages": []}
        for m, v in (("GNMT", "1.4 · 10^20"), ("FooNet", "2.3 · 10^19"), ("Other", "n/a"))
    ]
    driver, _ = neo4j_mock(lambda q, p: rows)
    (line,) = sv2.comparison_tables(driver, "FooNet")
    assert line.endswith("**FooNet: 2.3 · 10^19** | GNMT: 1.4 · 10^20 | Other: n/a")


def test_graph_facts_issue_parameterised_queries_for_the_primary_model():
    def rows(q, p):
        assert p.get("p") in (None, "FooNet")
        if "HAS_COMPONENT]->(c:Entity)" in q:
            return [
                {
                    "comp": "ViT encoder",
                    "parts": ["patch embed"],
                    "chunks": ["chunk_00005"],
                    "part_chunks": [["chunk_00006"], None],
                }
            ]
        if "USES]->(x:Entity)" in q:
            return [{"tech": "MoE", "ty": "TECHNIQUE", "mc": 3, "chunks": ["chunk_00002"]}]
        return []

    driver, session = neo4j_mock(rows)
    facts = sv2.graph_facts("architecture", driver, "FooNet")
    assert facts == [
        "FooNet has component ViT encoder (which uses/contains: patch embed)",
        "FooNet uses MoE (technique)",
    ]
    assert [f.chunks for f in facts] == [("chunk_00005", "chunk_00006"), ("chunk_00002",)]
    assert all(p.get("p") == "FooNet" for _, p in cypher_calls(session))  # never string-interpolated
    assert sv2.graph_facts("architecture", driver, "") == []


def test_graph_facts_fetch_the_whole_score_pool_as_a_parameter():
    # FYP-132: no `ev DESC` cut at 20 / 6 in Cypher; select_graph_facts ranks the pool.
    for field in ("results", "abstract"):
        driver, session = neo4j_mock(lambda q, p: [])
        sv2.graph_facts(field, driver, "FooNet")
        assert [p["n"] for q, p in cypher_calls(session) if "LIMIT $n" in q] == [sv2.SCORE_FACT_POOL]


def test_graph_facts_are_deduplicated():
    driver, _ = neo4j_mock(
        lambda q, p: (
            [
                {
                    "metric": f"m{i % 40}",
                    "value": "1",
                    "dataset": "",
                    "setting": "",
                    "ev": 1,
                    "pages": [],
                    "hib": "unknown",
                }
                for i in range(80)
            ]
            if "SCORED_ON]->(met:Entity)" in q and "RETURN met.name" in q
            else []
        )
    )
    facts = sv2.graph_facts("results", driver, "FooNet")
    assert len(facts) == len(set(facts)) == 40
    assert all(f.kind == "score" and f.stated == ("1",) for f in facts)


def test_graph_facts_merge_the_source_chunks_of_duplicate_lines():
    def rows(q, p):
        if "SCORED_ON]->(met:Entity)" in q and "RETURN met.name" in q:
            base = {"metric": "BLEU", "value": "28.4", "dataset": "", "setting": "", "ev": 1, "pages": [], "hib": "yes"}
            return [{**base, "chunks": ["chunk_00009"]}, {**base, "chunks": ["chunk_00004"]}]
        return []

    driver, _ = neo4j_mock(rows)
    (fact,) = sv2.graph_facts("conclusion", driver, "FooNet")
    assert fact == "FooNet — BLEU (higher is better): 28.4" and fact.chunks == ("chunk_00004", "chunk_00009")


def test_graph_facts_from_a_v1_graph_have_no_source_chunks():
    driver, _ = neo4j_mock(lambda q, p: [{"tech": "MoE", "ty": "", "mc": 1}] if "USES]->(x" in q else [])
    (fact,) = sv2.graph_facts("architecture", driver, "FooNet")
    assert fact.chunks == ()


def test_graph_fact_chunks_are_capped():
    fact = sv2.GraphFact("x", [f"chunk_{i:05d}" for i in range(20, 0, -1)])
    assert fact.chunks == tuple(f"chunk_{i:05d}" for i in range(1, sv2.MAX_FACT_CHUNKS + 1))


# ─────────────────────────────────────────────
# FYP-132: graph facts selected by relevance, within the evidence budget
# ─────────────────────────────────────────────
def score(text: str, value: str, chunks=("chunk_00009",), dataset="Fox", setting="", ev=1) -> sv2.GraphFact:
    return sv2.GraphFact(
        f"FooNet — {text}: {value}", chunks, kind="score", stated=[value], dataset=dataset, setting=setting, ev=ev
    )


def chunk(cid: str, text: str) -> dict:
    return {"id": cid, "text": text}


def test_a_score_fact_its_chosen_source_chunk_prints_is_dropped():
    printed = score("accuracy on Fox", "97.3%", ["chunk_00004"])
    elsewhere = score("accuracy on Fox [Tiny]", "91.2", ["chunk_00004"])  # source chosen, value not printed
    unchosen = score("accuracy on Fox [Large]", "98.1", ["chunk_00009"])  # complementary: source not chosen
    no_source = score("BLEU", "28.4", [])  # v1 graph: nothing to check against
    chunks = [chunk("chunk_00004", "FooNet — Fox: accuracy 97.3; Large 98.1"), chunk("chunk_00010", "91.2")]
    dropped: list[dict] = []
    kept = sv2.select_graph_facts("results", [printed, elsewhere, unchosen, no_source], chunks, dropped=dropped)
    assert kept == [elsewhere, unchosen, no_source]
    assert dropped == [{"text": str(printed), "reason": "stated"}]


def test_entity_facts_are_dropped_by_name_and_comparison_lines_never():
    comp = sv2.GraphFact(
        "FooNet has component ViT encoder (which uses/contains: patch embed)",
        ["chunk_00005"],
        stated=["ViT encoder", "patch embed"],
    )
    half = sv2.GraphFact("FooNet uses MoE (technique)", ["chunk_00005"], stated=["MoE"])
    line = sv2.GraphFact(
        "accuracy on Fox (higher is better): **FooNet: 97.3** | BarNet: 95.0",
        ["chunk_00005"],
        kind="comparison",
        dataset="Fox",
    )
    plain = sv2.GraphFact("FooNet uses MoE", ["chunk_00005"])  # nothing to check: kept
    chunks = [chunk("chunk_00005", "The vit Encoder splits the image (Patch Embed). FooNet 97.3, BarNet 95.0.")]
    kept = sv2.select_graph_facts("architecture", [comp, half, line, plain], chunks)
    assert kept == [line, half, plain]


def test_facts_rank_comparisons_first_then_by_their_source_chunks_rerank_score():
    low = score("accuracy on Fox [Tiny]", "91.2", ["chunk_00001"])
    high = score("accuracy on Fox [Base]", "93.0", ["chunk_00002"])
    unranked = score("accuracy on Fox [Small]", "92.0", ["chunk_00003"])  # never a candidate
    line = sv2.GraphFact("accuracy on Fox: **FooNet: 93.0** | BarNet: 95.0", ["chunk_00003"], kind="comparison")
    candidates = [
        {"id": "chunk_00001", "rerank_score": 0.2},
        {"id": "chunk_00002", "rerank_score": 0.9},
        {"id": "chunk_00003", "rerank_score": None},
    ]
    kept = sv2.select_graph_facts("results", [low, high, unranked, line], [], candidates=candidates)
    assert kept == [line, high, low, unranked]


def test_ties_go_to_the_headline_column_then_the_headline_benchmark_then_evidence():
    side = score("edit distance on Bench", "0.37", dataset="Bench", setting="English / formula; Mode=Small")
    other = score("precision on Fox", "85.9%", dataset="Fox", setting="Vision Tokens=64", ev=3)
    head = score("edit distance on Bench", "0.22", dataset="Bench", setting="English / overall; Mode=Small")
    more = score("edit distance on Bench", "0.10", dataset="Bench", setting="Chinese / text; Mode=Small", ev=2)
    kept = sv2.select_graph_facts("results", [side, other, head, more], [])
    assert kept == [head, more, side, other]  # Bench has the most score facts: the headline benchmark


def test_graph_facts_take_what_the_rendered_chunks_and_figures_leave_of_the_budget(monkeypatch):
    # The budget is the length of build_evidence's text: ids, "table" / "figure", section and page
    # headers and the blank lines between blocks count, not just the chunk and figure texts.
    monkeypatch.setattr(sv2, "evidence_budget", lambda field, *counts: 1000)
    chunks = [
        {
            "id": "chunk_00002",
            "text": "c" * 400,
            "section": "4 Experiments > 4.2 Results",
            "page": "p.7",
            "type": "table",
        }
    ]
    figures = [{"id": "chunk_00003", "text": "f" * 200, "section": "4 Experiments", "page": "p.8"}]
    base = len(sv2.build_evidence(chunks, figures, [])[0])
    assert base > 400 + 200 + 40  # the headers are real characters
    fits = 1000 - base - len("\n\n[G1] ")  # what is left for the first fact's text
    exact = sv2.GraphFact("x" * fits, ["chunk_00001"])
    kept = sv2.select_graph_facts("results", [exact], chunks, figures)
    assert kept == [exact] and len(sv2.build_evidence(chunks, figures, kept)[0]) == 1000
    over = sv2.GraphFact("x" * (fits + 1), ["chunk_00001"])
    short = sv2.GraphFact("y" * 50, ["chunk_00001"])
    dropped: list[dict] = []
    kept = sv2.select_graph_facts("results", [over, short], chunks, figures, dropped=dropped)
    assert kept == [short]  # the long line does not fit, a shorter later one does
    assert dropped == [{"text": str(over), "reason": "budget"}]
    assert len(sv2.build_evidence(chunks, figures, kept)[0]) <= 1000


def test_the_rendered_evidence_never_exceeds_the_budget_with_many_facts():
    chunks = [{"id": f"chunk_{i:05d}", "text": "c" * 1100, "section": f"S{i}", "page": f"p.{i}"} for i in range(7)]
    figures = [{"id": "chunk_00090", "text": "f" * 2400, "section": "Fig", "page": "p.9"}]
    facts = [score(f"m{i} on Fox [Mode=M{i}]", f"{i}.25", [f"chunk_{i + 10:05d}"]) for i in range(20)]
    facts += [
        sv2.GraphFact(f"m{i} on Fox: **FooNet: 0.{i}** | " + "B: 0.9 | " * 50, kind="comparison") for i in range(3)
    ]
    kept = sv2.select_graph_facts("results", facts, chunks, figures)
    assert kept
    assert len(sv2.build_evidence(chunks, figures, kept)[0]) <= sv2.evidence_budget("results", 1, len(chunks))


def test_no_room_means_no_graph_facts():
    chunks = [{"id": "chunk_00001", "text": "c" * sv2.evidence_budget("abstract"), "section": "Intro"}]
    assert sv2.select_graph_facts("abstract", [sv2.GraphFact("y" * 10, ["chunk_00002"])], chunks) == []


def test_the_evidence_budget_is_the_chunk_budget_each_figure_its_headers_and_the_graph_allowance():
    fig, head, facts = sv2.FIGURE_CHARS, sv2.EVIDENCE_HEADER_CHARS, sv2.GRAPH_FACT_CHARS
    assert sv2.evidence_budget("results") == sv2.NUMERIC_CHUNK_BUDGET + fig + head * (sv2.MAX_CHUNKS + 1) + facts
    assert sv2.evidence_budget("abstract", 0, 5) == sv2.CHUNK_BUDGET_CHARS + fig + head * 6 + facts
    assert sv2.evidence_budget("abstract", 2, 7) == sv2.CHUNK_BUDGET_CHARS + 2 * fig + head * 9 + facts


def test_two_full_figures_and_a_full_chunk_budget_still_leave_the_comparison_lines_room():
    lines = [
        sv2.GraphFact(f"m{i} on Fox (lower is better): **FooNet: 0.{i}** | " + "B: 0.9 | " * 60, kind="comparison")
        for i in range(3)
    ]
    assert all(500 < len(line) < 600 for line in lines)
    chunks = [chunk("chunk_00001", "c" * sv2.NUMERIC_CHUNK_BUDGET)]
    figures = [{"id": f"chunk_0000{i}", "text": "f" * sv2.FIGURE_CHARS} for i in (2, 3)]
    assert sv2.select_graph_facts("results", lines, chunks, figures) == lines[:2]  # 1500 chars: two lines


def test_stated_needs_a_whole_name_and_a_value_beyond_small_integers():
    chosen = [chunk("chunk_00005", "For example, the same setting as Table 2 shows. Mix 2.5 then.")]
    sam = sv2.GraphFact("FooNet uses SAM", ["chunk_00005"], stated=["SAM"])  # "same" is not SAM
    small = score("rank on Fox", "2", ["chunk_00005"])  # "Table 2" is no value
    real = score("score on Fox", "2.5", ["chunk_00005"])
    padded = score("PPL on Fox", "5.00", ["chunk_00006"])  # a decimal, though small
    chosen.append(chunk("chunk_00006", "PPL 5.00"))
    kept = sv2.select_graph_facts("results", [sam, small, real, padded], chosen)
    assert kept == [sam, small]


def test_a_float_evidence_count_is_kept_as_an_integer():
    assert score("x", "1.5", ev=2.0).ev == 2 and score("x", "1.5", ev="n/a").ev == 1


def test_score_facts_are_capped_per_field_after_ranking():
    facts = [score(f"m{i} on Fox", f"{i}.5", [f"chunk_{i:05d}"]) for i in range(30)]
    candidates = [{"id": f"chunk_{i:05d}", "rerank_score": i / 100} for i in range(30)]  # the last are best
    other = sv2.GraphFact("FooNet has component ViT", ["chunk_00000"], stated=["ViT"])
    dropped: list[dict] = []
    kept = sv2.select_graph_facts("abstract", [*facts, other], [], candidates=candidates, dropped=dropped)
    assert kept == [*facts[29:23:-1], other]  # the 6 best scores; other kinds are not capped
    assert {d["reason"] for d in dropped} == {"limit"} and len(dropped) == 24
    assert len(sv2.select_graph_facts("results", facts, [], candidates=candidates)) == sv2.SCORE_FACT_LIMITS["results"]


def test_merged_graph_facts_keep_their_kind_and_selection_fields():
    def rows(q, p):
        if "SCORED_ON]->(met:Entity)" in q and "RETURN met.name" in q:
            base = {
                "metric": "BLEU",
                "value": "28.4",
                "dataset": "WMT",
                "setting": "EN-DE",
                "ev": 2,
                "pages": [],
                "hib": "yes",
            }
            return [{**base, "chunks": ["chunk_00009"]}, {**base, "chunks": ["chunk_00004"]}]
        return []

    driver, _ = neo4j_mock(rows)
    (fact,) = sv2.graph_facts("results", driver, "FooNet")
    assert (fact.kind, fact.stated, fact.dataset, fact.setting, fact.ev) == ("score", ("28.4",), "WMT", "EN-DE", 2)
    assert fact.chunks == ("chunk_00004", "chunk_00009")


def headline_line(values=("0.221", "0.137"), chunks=("chunk_00048",)) -> sv2.GraphFact:
    rows = " | ".join(f"**FooNet [Mode=M{i}]: {v}**" for i, v in enumerate(values)) + " | BarNet [Tokens=256]: 0.287"
    return sv2.GraphFact(
        f"edit distance on Bench [English / overall] (lower is better) (p.11): {rows}",
        chunks,
        kind="comparison",
        dataset="Bench",
        setting="English / overall",
        stated=list(values),
        experiment=("edit distance", "Bench", "English / overall"),
        headline=True,
    )


def headline_score(value: str, mode: str, chunks=("chunk_00048",)) -> sv2.GraphFact:
    return sv2.GraphFact(
        f"FooNet — edit distance (lower is better) on Bench [English / overall; Mode={mode}]: {value}",
        chunks,
        kind="score",
        stated=[value],
        dataset="Bench",
        setting=f"English / overall; Mode={mode}",
        experiment=("edit distance", "Bench", "English / overall"),
    )


def breakdown_rows(n=6, chunk_id="chunk_00051") -> list[sv2.GraphFact]:
    """A per-category breakdown table: the primary's rows in another experiment (no baselines)."""
    return [
        sv2.GraphFact(
            f"FooNet — edit distance (lower is better) on Bench [Overall; Mode \\ Type M{i}]: 0.1{i}5",
            [chunk_id],
            kind="score",
            stated=[f"0.1{i}5"],
            dataset="Bench",
            setting=f"Overall; Mode \\ Type M{i}",
            experiment=("edit distance", "Bench", "Overall"),
        )
        for i in range(n)
    ]


def test_the_abstract_keeps_its_headline_line_and_no_other_score_rows():
    # FYP-132 regression (a DeepSeek-OCR-shaped case): the abstract lost its headline row (English /
    # overall) to a breakdown table whose chunk ranked higher. The headline line now comes first, the rows
    # it prints are not repeated, and the breakdown rows do not fill the free score slots.
    line = headline_line()
    small = headline_score("0.221", "M0")
    breakdown = breakdown_rows()
    approx = sv2.GraphFact(
        "FooNet — compression ratio [approximate]: 10× (p.18)",
        ["chunk_00078"],
        kind="score",
        stated=["10×"],
        setting="approximate",
        experiment=("compression ratio", "", "approximate"),
    )
    component = sv2.GraphFact("FooNet has component BarEncoder", ["chunk_00014"], stated=["BarEncoder"])
    candidates = [{"id": "chunk_00051", "rerank_score": 0.9}, {"id": "chunk_00048", "rerank_score": 0.1}]
    chunks = [chunk("chunk_00004", "FooNet compresses pages 10x."), chunk("chunk_00007", "An abstract.")]
    dropped: list[dict] = []
    kept = sv2.select_graph_facts(
        "abstract", [*breakdown, approx, small, component, line], chunks, candidates=candidates, dropped=dropped
    )
    assert kept == [line, component]
    reasons = {d["text"]: d["reason"] for d in dropped}
    assert reasons[str(small)] == "in_line"
    assert {reasons[str(f)] for f in (*breakdown, approx)} == {"not_headline"}


def test_the_abstract_leaves_its_score_slots_empty_when_its_chunks_state_the_headline():
    # An Attention-shaped case: the abstract chunk prints the headline results, so the headline lines are
    # stated; dev-set ablation rows must not take the free slots.
    lines = [
        sv2.GraphFact(
            f"BLEU on Task-{k} (higher is better) (p.1): **FooNet: {v}** | BarNet: {b}",
            ["chunk_00001"],
            kind="comparison",
            stated=[v],
            experiment=("BLEU", f"Task-{k}", ""),
            headline=True,
        )
        for k, v, b in (("A", "28.4", "26.3"), ("B", "41.8", "40.4"))
    ]
    ablations = [
        sv2.GraphFact(
            f"FooNet — BLEU (higher is better) on dev [dev; N={n}]: 2{n}.5",
            ["chunk_00040"],
            kind="score",
            stated=[f"2{n}.5"],
            dataset="dev",
            setting=f"dev; N={n}",
            experiment=("BLEU", "dev", "dev"),
        )
        for n in (2, 4, 6, 8)
    ]
    chunks = [chunk("chunk_00001", "FooNet reaches 28.4 BLEU on task A and 41.8 BLEU on task B.")]
    candidates = [{"id": "chunk_00040", "rerank_score": 0.8}]
    dropped: list[dict] = []
    kept = sv2.select_graph_facts("abstract", [*ablations, *lines], chunks, candidates=candidates, dropped=dropped)
    assert kept == []
    assert sorted(d["reason"] for d in dropped) == ["not_headline"] * 4 + ["stated"] * 2


def test_without_headline_lines_the_abstract_fills_its_score_slots_as_before():
    breakdown = breakdown_rows(8)
    kept = sv2.select_graph_facts("abstract", breakdown, [chunk("chunk_00001", "An abstract.")])
    assert kept == breakdown[:6]  # no headline experiment: the limit applies
    assert sv2.select_graph_facts("conclusion", breakdown, []) == breakdown[:6]  # other fields unchanged


def test_the_abstract_drops_its_headline_line_when_a_chosen_chunk_prints_its_values():
    line = headline_line()
    chunks = [chunk("chunk_00048", "Table 3 — FooNet M0: 0.221; M1: 0.137; BarNet: 0.287")]
    dropped: list[dict] = []
    assert sv2.select_graph_facts("abstract", [line], chunks, dropped=dropped) == []
    assert dropped == [{"text": str(line), "reason": "stated"}]
    partly = [chunk("chunk_00048", "Table 3 — FooNet M0: 0.221; BarNet: 0.287")]  # 0.137 missing: kept
    assert sv2.select_graph_facts("abstract", [line], partly) == [line]


def test_results_comparison_lines_are_never_stated_and_cover_their_rows():
    line = sv2.GraphFact(
        str(headline_line()),
        ["chunk_00048"],
        kind="comparison",
        stated=["0.221", "0.137"],
        experiment=("edit distance", "Bench", "English / overall"),
    )
    chunks = [chunk("chunk_00048", "FooNet M0: 0.221; M1: 0.137")]
    same = headline_score("0.137", "M1", ["chunk_00049"])
    other = score(
        "edit distance on Bench [Chinese / overall; Mode=M1]",
        "0.24",
        ["chunk_00049"],
        dataset="Bench",
        setting="Chinese / overall; Mode=M1",
    )
    kept = sv2.select_graph_facts("results", [same, other, line], chunks)
    assert kept == [line, other]


def test_graph_facts_give_the_abstract_its_headline_lines():
    rows = [
        {
            "model": m,
            "metric": "edit distance",
            "dataset": "Bench",
            "setting": f"English / overall; Mode={mode}",
            "row_setting": f"Mode={mode}" if m == "FooNet" else "",
            "value": v,
            "hib": "no",
            "ev": 1,
            "pages": [11],
            "chunks": ["chunk_00048"],
        }
        for m, mode, v in (("FooNet", "Small", "0.221"), ("FooNet", "Base", "0.137"), ("BarNet", "", "0.287"))
    ]

    def answer(q, p):
        if "RETURN m.name AS model" in q:  # comparison_tables
            return rows
        if "SCORED_ON]->(met:Entity)" in q and "RETURN met.name" in q:
            return [{**r, "metric": r["metric"]} for r in rows if r["model"] == "FooNet"]
        return []

    driver, _ = neo4j_mock(answer)
    facts = sv2.graph_facts("abstract", driver, "FooNet")
    (line,) = [f for f in facts if f.kind == "comparison"]
    assert line.headline and set(line.stated) == {"0.221", "0.137"}
    scores = [f for f in facts if f.kind == "score"]
    assert scores and all(f.experiment == line.experiment for f in scores)
    kept = sv2.select_graph_facts("abstract", facts, [chunk("chunk_00001", "abstract text")])
    assert kept == [line]  # its two rows are printed by the line
    assert not any(f.kind == "comparison" for f in sv2.graph_facts("conclusion", driver, "FooNet"))


# ─────────────────────────────────────────────
# Retrieval levels (the hybrid-vs-vector ablation): each level adds one component
# ─────────────────────────────────────────────
_TRAINING_Q = sv2.SUMMARY_SCHEMA["training"]


def _level_chunks() -> list[sv2.ChunkRec]:
    return [
        rec(0, "What training procedure datasets experimental setup were used", role="other"),
        rec(1, "epochs learning rate batch size optimizer AdamW", role="other"),  # lexical (field query)
        rec(2, "Unrelated words here entirely.", role="training"),  # section-role list only
        rec(3, "nothing in common at all", role="other"),
    ]


def _level_ids(level: str, corpus: sv2.Corpus, models: FakeModels, **kw) -> set[str]:
    return {g["id"] for g in sv2.retrieve("training", _TRAINING_Q, corpus, models, level=level, **kw)}


def test_retrieval_levels_are_ordered_and_full_is_the_default():
    assert sv2.RETRIEVAL_LEVELS == ("dense", "hybrid", "nograph", "full")
    emb = FakeEmbedder()
    corpus = corpus_of(_level_chunks(), emb)
    default = {g["id"] for g in sv2.retrieve("training", _TRAINING_Q, corpus, FakeModels(emb))}
    assert default == _level_ids("full", corpus, FakeModels(emb))


def test_section_roles_enter_only_at_the_structured_levels():
    emb = FakeEmbedder()
    corpus = corpus_of(_level_chunks(), emb)
    corpus.emb[2] = 0.0  # c2 shares no hashed token with the queries: only its role can admit it
    for level in ("dense", "hybrid"):
        assert "c2" not in _level_ids(level, corpus, FakeModels(emb))
    for level in ("nograph", "full"):
        got = _level_ids(level, corpus, FakeModels(emb))
        assert "c2" in got and "c3" not in got


def test_dense_level_uses_only_the_embeddings():
    corpus = corpus_of(_level_chunks())  # no vectors: dense retrieval has nothing to rank
    assert sv2.retrieve("training", _TRAINING_Q, corpus, FakeModels(), level="dense") == []
    assert "c1" in _level_ids("hybrid", corpus, FakeModels())  # BM25 finds the field-query chunk


def test_dense_level_never_calls_the_reranker_and_hybrid_does():
    emb = FakeEmbedder()
    corpus = corpus_of(_level_chunks(), emb)
    rr = FakeReranker()
    assert _level_ids("dense", corpus, FakeModels(emb, rr))
    assert rr.calls == []
    _level_ids("hybrid", corpus, FakeModels(emb, rr))
    assert len(rr.calls) == 1


def test_only_the_full_level_gives_expansion_the_knowledge_graph(monkeypatch):
    seen: list[tuple[list, list, list]] = []

    def fake_expand(field, seeds, chunks, mentions=(), relations=(), sources=(), cap=12):
        seen.append((list(mentions), list(relations), list(sources)))
        return []

    monkeypatch.setattr(sv2, "expand_passages", fake_expand)
    emb = FakeEmbedder()
    corpus = corpus_of(_level_chunks(), emb)
    corpus.mentions = [{"chunk": "c0", "name": "FooNet"}]
    corpus.relations = [{"type": "USES", "src": "FooNet", "tgt": "AdamW", "source_chunks": ["c1"]}]
    policy = sv2.EvidencePolicy("gemini", (), 24000, 14000, 14, 12)
    for level in ("dense", "hybrid", "nograph", "full"):
        _level_ids(level, corpus, FakeModels(emb), policy=policy, sources=["c1"])
    assert seen == [([], [], []), (corpus.mentions, corpus.relations, ["c1"])]


def test_an_unknown_retrieval_level_is_rejected():
    with pytest.raises(ValueError, match="retrieval level"):
        sv2.retrieve("training", _TRAINING_Q, corpus_of(_level_chunks()), FakeModels(), level="graph-only")
