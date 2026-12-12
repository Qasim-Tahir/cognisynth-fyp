"""
summarize_v2 coverage-aware candidate admission (FYP-33): the training field's rerank pool must hold
procedure, data-breakdown and implementation passages, without growing past RERANK_POOL pairs.

Two offline corpora: a replay of the recorded document-OCR paper (tests/fixtures/summary_replay_ocr.json,
all 83 chunks plus the training trace of a real CI run) and a synthetic language-model paper that is
structured differently (no data-engine section, the data breakdown sits in an unrelated section).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import summarize_v2 as sv2
from tests.fixtures.fakes import FakeEmbedder, FakeModels, FakeReranker

REPLAY = json.loads((Path(__file__).parent.parent / "fixtures" / "summary_replay_ocr.json").read_text())
SCENE_OCR = "chunk_00029"  # "10M data samples each for Chinese and English"; never entered the real pool


def _corpus(rows: list[dict], embed: FakeEmbedder | None = None) -> sv2.Corpus:
    import numpy as np

    chunks = [
        sv2.ChunkRec(
            id=r["id"],
            order=n,
            text=r["text"],
            section=r["section"],
            section_path=r["section"],
            role=r["role"],
            type=r.get("type", "text"),
            pages=[n + 1],
            figure_type="",
        )
        for n, r in enumerate(rows)
    ]
    c = sv2.Corpus(title="T", chunks=chunks, by_id={x.id: x for x in chunks})
    c.bm25 = sv2.BM25([x.text for x in chunks])
    if embed is not None:
        c.emb = np.asarray(embed.encode([x.text for x in chunks]), dtype=np.float32)
    return c


def _idx(corpus: sv2.Corpus, ids: list[str]) -> list[int]:
    pos = {c.id: n for n, c in enumerate(corpus.chunks)}
    return [pos[i] for i in ids]


def _trace(field: str, corpus: sv2.Corpus, models: FakeModels):
    trace: list[dict] = []
    got = sv2.retrieve(field, sv2.SUMMARY_SCHEMA[field], corpus, models, trace)
    return got, trace


# ─────────────────────────────────────────────
# Replay of the recorded run
# ─────────────────────────────────────────────
def test_recorded_pool_missed_the_scene_ocr_chunk_and_coverage_admits_it():
    corpus = _corpus(REPLAY["corpus_chunks"])
    recorded = [t["id"] for t in REPLAY["training"]["candidates"]]
    assert SCENE_OCR not in recorded and len(recorded) == sv2.RERANK_POOL  # the candidate-recall failure
    pool = _idx(corpus, recorded)
    eligible = {i for i, c in enumerate(corpus.chunks) if c.role not in sv2.NON_CONTENT_ROLES and c.type != "picture"}

    cats = sv2.coverage_rankings("training", corpus, FakeModels(), eligible)
    new_pool, admitted = sv2.admit_coverage(pool, cats)

    ids = [corpus.chunks[i].id for i in new_pool]
    assert SCENE_OCR in ids and admitted[_idx(corpus, [SCENE_OCR])[0]] == "data"
    assert len(new_pool) == len(pool) == sv2.RERANK_POOL and len(set(new_pool)) == len(new_pool)
    assert len(admitted) <= sv2.COVERAGE_MAX_EXTRA
    # the procedure chunks that were already in the pool stay; the data-mix chunk is protected too
    assert {"chunk_00036", "chunk_00037", "chunk_00038", "chunk_00035"} <= set(ids)
    # only the lowest-ranked entries were displaced
    dropped = set(recorded) - set(ids)
    assert len(dropped) == len(admitted)
    assert dropped <= {t["id"] for t in REPLAY["training"]["candidates"]}


def test_retrieve_on_the_replayed_corpus_keeps_the_pool_bounded_and_traces_admission():
    corpus = _corpus(REPLAY["corpus_chunks"])
    scores = REPLAY["training"]["rerank_scores"]
    by_text = {c.text: scores[c.id] for c in corpus.chunks if c.id in scores}
    rr = FakeReranker({text[:60]: s for text, s in by_text.items()})
    got, trace = _trace("training", corpus, FakeModels(reranker=rr))

    assert len(rr.calls[0]) <= sv2.RERANK_POOL  # no extra reranker pairs
    assert len(rr.calls) == 1  # and no extra reranker pass
    ids = [t["id"] for t in trace]
    assert len(ids) == len(set(ids)) <= sv2.RERANK_POOL
    assert SCENE_OCR in ids
    assert {t["admitted_by"] for t in trace} <= {"fused", "anchor"} | {
        f"coverage:{c}" for c in sv2.COVERAGE_QUERIES["training"]
    }
    tagged = {t["id"]: t["coverage"] for t in trace}
    assert "data" in tagged[SCENE_OCR]
    assert all(set(v) <= set(sv2.COVERAGE_QUERIES["training"]) for v in tagged.values())
    assert [g["id"] for g in got] == sorted((g["id"] for g in got), key=lambda i: corpus.by_id[i].order)


def test_a_coverage_admission_shows_up_in_the_trace_and_drops_the_tail_of_the_pool(monkeypatch):
    corpus = _corpus(REPLAY["corpus_chunks"])
    # force the real failure shape: narrow the pool so the scene-OCR chunk falls out of the fused top
    monkeypatch.setattr(sv2, "RERANK_POOL", 12)
    _, trace = _trace("training", corpus, FakeModels())
    adm = [t for t in trace if t["admitted_by"].startswith("coverage")]
    assert len(trace) <= 12 and len(adm) <= sv2.COVERAGE_MAX_EXTRA
    assert all(t["rrf_rank"] is None or t["rrf_rank"] > 12 for t in adm)  # admitted from beyond the fused pool
    assert SCENE_OCR in {t["id"] for t in trace}


# ─────────────────────────────────────────────
# A differently structured paper
# ─────────────────────────────────────────────
def _lm_paper() -> list[dict]:
    rows = [
        {"id": "m0", "section": "Abstract", "role": "abstract", "text": "We present a decoder-only language model."},
    ]
    for n in range(24):
        rows.append(
            {
                "id": f"arch{n}",
                "section": "3 Model > Architecture",
                "role": "method",
                "text": f"Layer {n} of the model uses "
                + " ".join(f"unit{n}x{k}" for k in range(14))
                + " attention heads; the experimental setup used is implemented and optimised "
                "elsewhere, with the datasets used and the method implemented and optimised there.",
            }
        )
    rows += [
        {
            "id": "proc",
            "section": "5 Recipe",
            "role": "other",
            "text": "Our recipe has two stages: stage one warms up the encoder alone, stage two tunes the whole network jointly.",
        },
        {
            "id": "mix",
            "section": "Corpus",
            "role": "other",
            "text": "Pretraining corpus mixture: 60% web pages, 25% code and 15% math, 300B samples in total with 50B per language.",
        },
        {
            "id": "impl",
            "section": "Appendix B",
            "role": "other",
            "text": "Runs use 64 GPUs, AdamW with a cosine schedule, and a global batch size of 4M tokens.",
        },
        {"id": "refs", "section": "References", "role": "references", "text": "[1] Someone. A paper. 2020."},
    ]
    return rows


@pytest.fixture
def tight_pool(monkeypatch):
    """A rerank pool the architecture passages can fill on their own (the real pool is 20 of 83 chunks)."""
    monkeypatch.setattr(sv2, "RERANK_POOL", 8)


def _retrieve_ids(corpus: sv2.Corpus):
    got, trace = _trace("training", corpus, FakeModels(reranker=FakeReranker()))
    return got, trace


def test_without_coverage_the_data_passage_never_enters_the_pool(tight_pool, monkeypatch):
    monkeypatch.setattr(sv2, "COVERAGE_QUERIES", {})
    _, trace = _retrieve_ids(_corpus(_lm_paper()))
    ids = {t["id"] for t in trace}
    assert "mix" not in ids  # the failure being fixed: the pool is full of architecture passages


def test_a_differently_structured_paper_keeps_procedure_data_and_implementation_candidates(tight_pool):
    corpus = _corpus(_lm_paper())
    rr = FakeReranker()
    _, trace = _trace("training", corpus, FakeModels(reranker=rr))
    ids = {t["id"]: t for t in trace}
    assert {"proc", "mix", "impl"} <= set(ids)
    assert len(rr.calls[0]) <= sv2.RERANK_POOL and len(trace) <= sv2.RERANK_POOL
    assert ids["mix"]["admitted_by"] == "coverage:data" and "data" in ids["mix"]["coverage"]
    assert "refs" not in ids  # non-content roles stay out
    assert sum(t["admitted_by"].startswith("coverage") for t in trace) <= sv2.COVERAGE_MAX_EXTRA


def test_dense_retrieval_feeds_coverage_too(tight_pool):
    corpus = _corpus(_lm_paper(), FakeEmbedder())
    _, trace = _trace("training", corpus, FakeModels(encoder=FakeEmbedder(), reranker=FakeReranker()))
    assert {"proc", "mix", "impl"} <= {t["id"] for t in trace}


def test_without_a_reranker_the_trace_still_records_admission(tight_pool):
    _, trace = _trace("training", _corpus(_lm_paper()), FakeModels())
    adm = {t["id"] for t in trace if t["admitted_by"].startswith("coverage")}
    assert "mix" in {t["id"] for t in trace} and adm
    assert all(t["rerank_score"] is None for t in trace)


# ─────────────────────────────────────────────
# Other fields, edge cases
# ─────────────────────────────────────────────
@pytest.mark.parametrize("field", ["results", "architecture", "problem"])
def test_fields_without_coverage_categories_select_exactly_as_before(field, monkeypatch):
    corpus = _corpus(_lm_paper())
    got, trace = _trace(field, corpus, FakeModels(reranker=FakeReranker()))
    monkeypatch.setattr(sv2, "COVERAGE_QUERIES", {})
    got0, trace0 = _trace(field, corpus, FakeModels(reranker=FakeReranker()))
    assert got == got0 and trace == trace0
    assert all(t["coverage"] == [] and t["admitted_by"] in {"fused", "anchor"} for t in trace)


def test_admit_coverage_never_exceeds_the_pool_cap_and_protects_wanted_chunks(monkeypatch):
    monkeypatch.setattr(sv2, "RERANK_POOL", 4)
    pool = [0, 1, 2, 3]
    cats = {"a": [[9, 8], [7]], "b": [[0]], "c": [[6], [5]]}
    new, admitted = sv2.admit_coverage(pool, cats)
    assert len(new) == len(pool) and len(admitted) <= sv2.COVERAGE_MAX_EXTRA
    assert 0 in new  # wanted by b: not evictable
    assert admitted[9] == "a" and admitted[6] == "c"
    assert sv2.admit_coverage(pool, {"a": [[0, 1]]}) == (pool, {})  # already present: nothing changes


def test_admit_coverage_uses_free_room_before_evicting(monkeypatch):
    monkeypatch.setattr(sv2, "RERANK_POOL", 3)
    new, admitted = sv2.admit_coverage([0], {"a": [[7]]})
    assert new == [0, 7] and admitted == {7: "a"}  # free room: nothing evicted
    new, admitted = sv2.admit_coverage([0, 1, 2], {"a": [[7]], "b": [[8]]})
    assert new == [0, 7, 8] and admitted == {7: "a", 8: "b"}


def test_admit_coverage_with_every_pool_entry_wanted_changes_nothing(monkeypatch):
    monkeypatch.setattr(sv2, "RERANK_POOL", 2)
    pool = [0, 1]
    new, admitted = sv2.admit_coverage(pool, {"a": [[0]], "b": [[1]], "c": [[2]]})
    assert new == pool and admitted == {}


def test_coverage_rankings_skip_ineligible_and_empty_categories():
    corpus = _corpus(_lm_paper())
    refs = _idx(corpus, ["refs"])[0]
    assert sv2.coverage_rankings("results", corpus, FakeModels(), {refs}) == {}
    cats = sv2.coverage_rankings("training", corpus, FakeModels(), {refs})
    assert all(refs not in r for rs in cats.values() for r in rs)


# ─────────────────────────────────────────────
# Packing: coverage slots within MAX_CHUNKS (FYP-34)
# ─────────────────────────────────────────────
def _replay_pack(slots: dict[str, int]):
    corpus = _corpus(REPLAY["corpus_chunks"])
    pos = {c.id: n for n, c in enumerate(corpus.chunks)}
    ranked = [(pos[t["id"]], t["rerank_score"]) for t in REPLAY["training"]["candidates"]]
    eligible = {i for i, c in enumerate(corpus.chunks) if c.role not in sv2.NON_CONTENT_ROLES and c.type != "picture"}
    cats = sv2.coverage_rankings("training", corpus, FakeModels(), eligible)
    chosen, status, reserved = sv2._pack(ranked, corpus.chunks, sv2.CHUNK_BUDGET_CHARS, slots, cats)
    return corpus, chosen, status, reserved


def test_plain_packing_reproduces_the_recorded_selection():
    corpus, chosen, _, reserved = _replay_pack({})
    assert sorted(corpus.chunks[i].id for i, _ in chosen) == REPLAY["training"]["chosen_before"]
    assert reserved == {}


def test_coverage_packing_keeps_procedure_and_data_chunks_the_recorded_run_dropped():
    corpus, chosen, status, reserved = _replay_pack(sv2.COVERAGE_SLOTS["training"])
    ids = sorted(corpus.chunks[i].id for i, _ in chosen)
    assert ids == REPLAY["training"]["chosen_after"]
    assert {"chunk_00035", "chunk_00036"} <= set(ids)  # mixture + 8192 length; the two training stages
    assert {"chunk_00035", "chunk_00036"}.isdisjoint(REPLAY["training"]["chosen_before"])
    assert len(chosen) <= sv2.MAX_CHUNKS
    assert sum(len(corpus.chunks[i].text) for i, _ in chosen) <= sv2.CHUNK_BUDGET_CHARS
    assert set(reserved.values()) == {"procedure", "data", "implementation"}
    assert all(status[i] == "chosen" for i in reserved)


def _arch_outscores() -> FakeReranker:
    # architecture passages score far above the recipe / mixture / hardware passages
    return FakeReranker({"Layer ": 0.9, "two stages": 0.2, "corpus mixture": 0.1, "64 GPUs": 0.1})


def test_architecture_cannot_consume_every_slot():
    corpus = _corpus(_lm_paper())
    got, trace = _trace("training", corpus, FakeModels(reranker=_arch_outscores()))
    ids = [g["id"] for g in got]
    assert {"proc", "mix", "impl"} <= set(ids)
    assert len(ids) == sv2.MAX_CHUNKS == sum(1 for t in trace if t["status"] == "chosen")
    assert sum(i.startswith("arch") for i in ids) == sv2.MAX_CHUNKS - 3
    assert sum(len(corpus.by_id[i].text) for i in ids) <= sv2.CHUNK_BUDGET_CHARS
    by = {t["id"]: t for t in trace}
    assert {by[i]["reserved_for"] for i in ("proc", "mix", "impl")} == {"procedure", "data", "implementation"}
    assert [by[i]["status"] for i in ("proc", "mix", "impl")] == ["chosen"] * 3


def test_without_slots_architecture_takes_all_seven_and_the_trace_says_who_was_displaced(monkeypatch):
    _, trace = _trace("training", _corpus(_lm_paper()), FakeModels(reranker=_arch_outscores()))
    displaced = [t for t in trace if t["status"] == "displaced"]
    assert len(displaced) == 3 and all(t["id"].startswith("arch") and t["reserved_for"] is None for t in displaced)
    assert {t["status"] for t in trace} <= {"chosen", "displaced", "near_duplicate", "budget", "max_chunks"}
    monkeypatch.setattr(sv2, "COVERAGE_SLOTS", {})
    got, trace0 = _trace("training", _corpus(_lm_paper()), FakeModels(reranker=_arch_outscores()))
    assert all(g["id"].startswith("arch") for g in got)
    assert all(t["status"] != "displaced" and t["reserved_for"] is None for t in trace0)


def test_a_category_with_no_candidate_leaves_its_slots_to_the_general_fill():
    rows = [r for r in _lm_paper() if r["id"] != "impl"]
    got, trace = _trace("training", _corpus(rows), FakeModels(reranker=_arch_outscores()))
    ids = {g["id"] for g in got}
    assert {"proc", "mix"} <= ids and len(ids) == sv2.MAX_CHUNKS
    assert "implementation" not in {t["reserved_for"] for t in trace}


def test_reservations_respect_the_character_budget(monkeypatch):
    monkeypatch.setattr(sv2, "CHUNK_BUDGET_CHARS", 600)
    corpus = _corpus(_lm_paper())
    got, trace = _trace("training", corpus, FakeModels(reranker=_arch_outscores()))
    assert sum(len(g["text"]) for g in got) <= 600 or len(got) == 1
    assert any(t["status"] == "budget" for t in trace)


def test_reserved_chunks_are_still_deduplicated():
    rows = _lm_paper()
    rows.append({**next(r for r in rows if r["id"] == "mix"), "id": "mix_copy"})  # overlapping window
    got, _ = _trace("training", _corpus(rows), FakeModels(reranker=_arch_outscores()))
    assert len({g["id"] for g in got} & {"mix", "mix_copy"}) == 1


def test_data_slots_spread_over_the_category_queries():
    chunks = [
        sv2.ChunkRec(
            id=n, order=k, text=n, section="s", section_path="s", role="other", type="text", pages=[1], figure_type=""
        )
        for k, n in enumerate(["a", "b", "c", "d"])
    ]
    ranked = [(0, 0.9), (1, 0.8), (2, 0.7), (3, 0.1)]
    cats = {"data": [[0, 1], [2]]}  # a and b answer query 0; c answers query 1
    chosen, _, reserved = sv2._pack(ranked, chunks, 100, {"data": 2}, cats)
    assert [i for i, _ in chosen][:2] == [0, 2] and set(reserved.values()) == {"data"}  # b is passed over for c


# ─────────────────────────────────────────────
# Credit across categories (FYP-127)
# ─────────────────────────────────────────────
def _plain_chunks(names: list[str], role: str = "other") -> list[sv2.ChunkRec]:
    return [
        sv2.ChunkRec(
            id=n, order=k, text=n, section="s", section_path="s", role=role, type="text", pages=[1], figure_type=""
        )
        for k, n in enumerate(names)
    ]


def test_a_chunk_covering_two_categories_frees_the_second_slot():
    # "pipe" answers the procedure query and the implementation query; "arch" only the implementation one
    chunks = _plain_chunks(["pipe", "arch", "fill1", "fill2"])
    ranked = [(0, 0.9), (2, 0.5), (3, 0.4), (1, 0.1)]
    cats = {"procedure": [[0]], "implementation": [[0, 1]]}
    chosen, _, reserved = sv2._pack(ranked, chunks, 100, {"procedure": 1, "implementation": 1}, cats)
    assert reserved == {0: "procedure"}  # the implementation slot is not spent on "arch"
    assert [i for i, _ in chosen] == [0, 2, 3, 1]  # the freed slot goes to the general fill, in rank order


def test_a_slot_goes_only_to_a_chunk_that_covers_a_query_no_chosen_chunk_covers():
    chunks = _plain_chunks(["a", "b", "c", "d"])
    ranked = [(0, 0.9), (1, 0.8), (2, 0.7), (3, 0.1)]
    cats = {"data": [[0, 1], [0, 2]]}  # "a" answers both queries
    _, _, reserved = sv2._pack(ranked, chunks, 100, {"data": 2}, cats)
    assert reserved == {0: "data"}  # the second data slot has nothing new to cover


def test_only_a_querys_best_chunks_cover_it():
    # "late" is third for the query: chosen for procedure, it does not count as covering the data query
    chunks = _plain_chunks(["late", "x", "y", "best"])
    ranked = [(0, 0.9), (1, 0.8), (2, 0.7), (3, 0.1)]
    cats = {"procedure": [[0]], "data": [[3, 1, 0]]}
    assert sv2.COVERAGE_PACK_TOP == 2
    _, _, reserved = sv2._pack(ranked, chunks, 100, {"procedure": 1, "data": 1}, cats)
    assert reserved == {0: "procedure", 1: "data"}  # the data slot is kept, for the best-ranked of its top two


def test_when_a_querys_best_chunks_are_duplicates_the_slot_takes_the_next_in_its_list():
    # review case: B and C (the data query's top two) repeat A's window; D, third, is still reserved
    names = ["A", "B", "C", "D"] + [f"f{n}" for n in range(8)]
    chunks = _plain_chunks(names)
    for k in (0, 1, 2):
        chunks[k].text = "the same window of words in all three"
    chunks[3].text = "a distinct data passage"
    ranked = [(0, 0.99)] + [(4 + n, 0.9 - n / 100) for n in range(8)] + [(1, 0.05), (2, 0.04), (3, 0.03)]
    cats = {"procedure": [[0]], "data": [[1, 2, 3]]}
    chosen, status, reserved = sv2._pack(ranked, chunks, 10_000, {"procedure": 1, "data": 1}, cats)
    assert reserved == {0: "procedure", 3: "data"}
    assert status[1] == status[2] == "near_duplicate" and len(chosen) == sv2.MAX_CHUNKS


FYP127 = json.loads((Path(__file__).parent.parent / "fixtures" / "packing_fyp127.json").read_text())


def _replay_fyp127(case: dict):
    chunks = [
        sv2.ChunkRec(
            id=cid,
            order=n,
            text=c["text"],
            section=c["role"],
            section_path=c["role"],
            role=c["role"],
            type=c["type"],
            pages=[1],
            figure_type="",
        )
        for n, (cid, c) in enumerate(case["chunks"].items())
    ]
    pos = {c.id: n for n, c in enumerate(chunks)}
    other = iter(range(-1, -1000, -1))  # a query's chunk that is not a candidate keeps its place in the list
    cats = {k: [[pos[i] if i in pos else next(other) for i in r] for r in v] for k, v in case["query_lists"].items()}
    ranked = [(pos[cid], score) for cid, score in case["ranked"]]
    topic = {i for i, _ in ranked if chunks[i].role in sv2.FIELD_ROLES["training"]}
    chosen, _, reserved = sv2._pack(
        ranked,
        chunks,
        sv2.CHUNK_BUDGET_CHARS,
        sv2.COVERAGE_SLOTS["training"],
        cats,
        table_cap=sv2.TABLE_CHUNK_CAP,
        topic_first=topic,
    )
    return chunks, chosen, reserved


@pytest.mark.parametrize("case", FYP127["cases"], ids=lambda c: c["paper"])
def test_saved_runs_training_packs_as_replayed(case):
    chunks, chosen, _ = _replay_fyp127(case)
    assert sorted(chunks[i].id for i, _ in chosen) == case["chosen_after"]
    assert len(chosen) <= sv2.MAX_CHUNKS and sum(len(chunks[i].text) for i, _ in chosen) <= sv2.CHUNK_BUDGET_CHARS


def test_deepseek_training_packs_the_mixture_and_sequence_length():
    case = next(c for c in FYP127["cases"] if c["paper"] == "deepseek")
    chunks, chosen, reserved = _replay_fyp127(case)
    text = " ".join(chunks[i].text for i, _ in chosen)
    assert "chunk_00034" in {chunks[i].id for i, _ in chosen} and "chunk_00034" not in case["chosen_before"]
    assert "70%" in text and "8192" in text  # the OCR / general-vision / text mixture and the sequence length
    assert "chunk_00017" not in {chunks[i].id for i, _ in chosen}  # the architecture passage no longer holds a slot
    assert {chunks[i].id: c for i, c in reserved.items()}["chunk_00034"] == "data"
