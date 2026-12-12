"""
summarize_v2 complementary packing (FYP-100): table slots and a per-table cap for evaluation / results,
topic-first fill for training / architecture. The pool, the reranker pairs and every other field are
unchanged. Replays four real rankings (tests/fixtures/packing_fyp8.json: bge-m3 + bge-reranker-v2-m3 on
the frozen FYP-8 corpora) and checks the mechanics on small synthetic rankings.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import summarize_v2 as sv2
from tests.fixtures.fakes import FakeModels, FakeReranker

FIXTURE = json.loads((Path(__file__).parent.parent / "fixtures" / "packing_fyp8.json").read_text())


def _chunk(cid: str, text: str, role: str = "results", ctype: str = "text", n: int = 0) -> sv2.ChunkRec:
    return sv2.ChunkRec(
        id=cid, order=n, text=text, section=role, section_path=role, role=role, type=ctype, pages=[1], figure_type=""
    )


def _replay(case: dict):
    chunks = [_chunk(cid, c["text"], c["role"], c["type"], n) for n, (cid, c) in enumerate(case["chunks"].items())]
    pos = {c.id: n for n, c in enumerate(chunks)}
    ranked = [(pos[cid], score) for cid, score in case["ranked"]]
    return chunks, ranked


def _complementary(field: str, chunks, ranked) -> dict:
    return {
        "table_slots": sv2.TABLE_SLOTS if field in sv2.TABLE_SLOT_FIELDS else 0,
        "table_cap": sv2.TABLE_CHUNK_CAP if field in sv2.TABLE_CAP_FIELDS else 0,
        "topic_first": (
            {i for i, _ in ranked if chunks[i].role in sv2.FIELD_ROLES[field]}
            if field in sv2.TOPIC_FIRST_FIELDS
            else None
        ),
    }


# ─────────────────────────────────────────────
# Replays of the FYP-8 corpora
# ─────────────────────────────────────────────
@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda c: f"{c['paper']}-{c['field']}")
def test_replayed_rankings_pack_as_recorded_before_and_after(case):
    chunks, ranked = _replay(case)
    budget = sv2.NUMERIC_CHUNK_BUDGET if case["field"] in sv2.NUMERIC_FIELDS else sv2.CHUNK_BUDGET_CHARS
    plain, _, _ = sv2._pack(ranked, chunks, budget)
    assert sorted(chunks[i].id for i, _ in plain) == case["chosen_before"]
    chosen, _, _ = sv2._pack(ranked, chunks, budget, **_complementary(case["field"], chunks, ranked))
    assert sorted(chunks[i].id for i, _ in chosen) == case["chosen_after"]
    assert len(chosen) <= sv2.MAX_CHUNKS and sum(len(chunks[i].text) for i, _ in chosen) <= budget
    labels = [sv2.table_label(chunks[i]) for i, _ in chosen]
    assert all(labels.count(x) <= sv2.TABLE_CHUNK_CAP for x in set(labels) - {None})


def _case(paper: str, field: str) -> dict:
    return next(c for c in FIXTURE["cases"] if (c["paper"], c["field"]) == (paper, field))


def test_deepseek_results_keep_the_fox_table_beside_the_omnidocbench_windows():
    # 12 reviewed facts sit in the Fox Table 2 chunk, filed under a training section by the parse
    case = _case("deepseek", "results")
    assert "chunk_00041" not in case["chosen_before"] and "chunk_00041" in case["chosen_after"]
    before = [cid for cid in case["chosen_before"] if case["chunks"][cid]["text"].startswith("Table 3")]
    after = [cid for cid in case["chosen_after"] if case["chunks"][cid]["text"].startswith("Table 3")]
    assert len(before) == 4 and len(after) == 2  # four row windows of one table were crowding it out


def test_paper2video_results_keep_main_and_cost_tables_not_the_related_work_table():
    case = _case("paper2video", "results")
    assert {"chunk_00044", "chunk_00049"} <= set(case["chosen_after"])
    assert "chunk_00012" in case["chosen_before"] and "chunk_00012" not in case["chosen_after"]
    assert case["chunks"]["chunk_00012"]["role"] == "related_work"


def test_attention_evaluation_keeps_the_parsing_table():
    case = _case("attention", "evaluation")
    assert "chunk_00044" not in case["chosen_before"] and "chunk_00044" in case["chosen_after"]


def test_attention_architecture_fills_with_method_passages_first():
    case = _case("attention", "architecture")
    roles_before = [case["chunks"][c]["role"] for c in case["chosen_before"]]
    roles_after = [case["chunks"][c]["role"] for c in case["chosen_after"]]
    assert roles_before.count("method") < roles_after.count("method") == len(roles_after)


# ─────────────────────────────────────────────
# Mechanics on synthetic rankings
# ─────────────────────────────────────────────
@pytest.mark.parametrize(
    ("text", "ctype", "label"),
    [
        ("Table 3: Table 3 | OmniDocBench", "table", "Table 3"),
        ("  table A1: ablations", "table", "Table A1"),
        ("Table 3 shows that…", "text", None),
        ("Results for each mode", "table", None),
    ],
)
def test_table_label(text, ctype, label):
    assert sv2.table_label(_chunk("x", text, ctype=ctype)) == label


def _tables_case():
    chunks = [
        _chunk("t3a", "Table 3: windows a " + "x " * 50, ctype="table"),
        _chunk("t3b", "Table 3: windows b " + "y " * 50, ctype="table"),
        _chunk("t3c", "Table 3: windows c " + "z " * 50, ctype="table"),
        _chunk("t1", "Table 1: prior benchmarks " + "w " * 50, role="related_work", ctype="table"),
        _chunk("p1", "prose one " + "a " * 50),
        _chunk("p2", "prose two " + "b " * 50),
        _chunk("p3", "prose three " + "c " * 50),
        _chunk("p4", "prose four " + "d " * 50),
        _chunk("t2a", "Table 2: second table a " + "e " * 50, ctype="table"),
        _chunk("t2b", "Table 2: second table b " + "f " * 50, ctype="table"),
    ]
    return chunks, [(i, 1.0 - i / 100) for i in range(len(chunks))]


def test_table_slots_keep_distinct_tables_and_skip_related_work():
    chunks, ranked = _tables_case()
    plain, _, _ = sv2._pack(ranked, chunks, 100_000)
    assert [chunks[i].id for i, _ in plain] == ["t3a", "t3b", "t3c", "t1", "p1", "p2", "p3"]
    chosen, status, reserved = sv2._pack(ranked, chunks, 100_000, table_slots=3, table_cap=2)
    ids = [chunks[i].id for i, _ in chosen]
    assert ids == ["t3a", "t3b", "t2a", "t2b", "t1", "p1", "p2"]  # two tables, then the fill in rank order
    assert {chunks[i].id: r for i, r in reserved.items()} == {
        "t3a": "table",
        "t3b": "table",
        "t2a": "table",
        "t2b": "table",
    }
    assert status[2] == "table_cap"  # t3c


def test_topic_first_fills_on_topic_chunks_before_higher_ranked_others():
    chunks = [_chunk(f"m{n}", f"method passage {n} " + "q " * 30, role="method") for n in range(5)]
    chunks += [_chunk(f"d{n}", f"data passage {n} " + "r " * 30, role="data") for n in range(3)]
    ranked = [(i, 1.0 - i / 100) for i in range(len(chunks))]
    chosen, _, _ = sv2._pack(ranked, chunks, 100_000, topic_first={5, 6, 7})
    assert [chunks[i].id for i, _ in chosen] == ["d0", "d1", "d2", "m0", "m1", "m2", "m3"]


def test_defaults_pack_exactly_as_before():
    chunks, ranked = _tables_case()
    assert sv2._pack(ranked, chunks, 2_000) == sv2._pack(
        ranked, chunks, 2_000, table_slots=0, table_cap=0, topic_first=None
    )


# ─────────────────────────────────────────────
# short passages: half a slot of the passage cap (2026-11-15)
# ─────────────────────────────────────────────
def _long_and_short(order: str):
    """'L' a 900-character passage, 'S' a 130-character fragment, ranked in the order given."""
    chunks = [
        _chunk(f"{k}{n}", f"{k} passage {n} " + (f"w{n} ") * (300 if k == "L" else 40), role="method", n=n)
        for n, k in enumerate(order)
    ]
    return chunks, [(i, 1.0 - i / 100) for i in range(len(chunks))]


def test_short_passages_count_half_a_slot_so_the_cap_no_longer_cuts_a_whole_passage():
    chunks, ranked = _long_and_short("LSSLLS")
    assert all(len(c.text) <= sv2.SHORT_PASSAGE_CHARS for c in chunks if c.id[0] == "S")
    old, _, _ = sv2._pack(ranked, chunks, 100_000, max_chunks=4)
    new, status, _ = sv2._pack(ranked, chunks, 100_000, max_chunks=4, short_chars=sv2.SHORT_PASSAGE_CHARS)
    assert [chunks[i].id for i, _ in old] == ["L0", "S1", "S2", "L3"]
    assert [chunks[i].id for i, _ in new] == ["L0", "S1", "S2", "L3", "L4"]  # 1 + 0.5 + 0.5 + 1 + 1 slots
    assert 5 not in status  # the cap is full: the last fragment is never reached


def test_half_a_slot_left_takes_a_fragment_but_not_a_whole_passage():
    chunks, ranked = _long_and_short("SLLLS")
    new, status, _ = sv2._pack(ranked, chunks, 100_000, max_chunks=3, short_chars=sv2.SHORT_PASSAGE_CHARS)
    assert [chunks[i].id for i, _ in new] == ["S0", "L1", "L2", "S4"]
    assert status[3] == "max_chunks"


def test_the_expanded_policy_counts_fragments_as_half_and_legacy_does_not(monkeypatch):
    monkeypatch.delenv("V2_EVIDENCE_POLICY", raising=False)
    chunks = [_chunk(f"s{n}", f"approach method idea {n} " + (f"v{n} ") * 20, role="method", n=n) for n in range(18)]
    reranker = FakeReranker({"approach": 0.5})

    def run(policy):
        got = sv2.retrieve(
            "approach", sv2.SUMMARY_SCHEMA["approach"], _corpus(chunks), FakeModels(reranker=reranker), policy=policy
        )
        return len(got)

    gemini = sv2.evidence_policy(["gemini:gemini-3.5-flash-lite"])
    assert gemini.max_chunks == 28 and run(gemini) == 18  # 18 fragments fill 9 of the 28 slots
    assert run(sv2.evidence_policy([])) == sv2.MAX_CHUNKS  # legacy replay: one fragment, one slot


# ─────────────────────────────────────────────
# retrieve: other fields untouched, trace
# ─────────────────────────────────────────────
def _corpus(chunks):
    c = sv2.Corpus(title="T", chunks=chunks, by_id={x.id: x for x in chunks})
    c.bm25 = sv2.BM25([x.text for x in chunks])
    return c


def test_fields_outside_the_four_select_exactly_as_before(monkeypatch):
    fixture = json.loads((Path(__file__).parent.parent / "fixtures" / "summary_replay_ocr.json").read_text())
    chunks = [
        _chunk(r["id"], r["text"], r["role"], r.get("type", "text"), n) for n, r in enumerate(fixture["corpus_chunks"])
    ]
    reranker = FakeReranker({"Table": 0.5, "data": 0.3, "model": 0.2})
    others = [
        f for f in sv2.SUMMARY_SCHEMA if f not in sv2.TABLE_SLOT_FIELDS | sv2.TABLE_CAP_FIELDS | sv2.TOPIC_FIRST_FIELDS
    ]
    assert len(others) == 7

    def run():
        out = {}
        for f in others:
            trace: list[dict] = []
            got = sv2.retrieve(f, sv2.SUMMARY_SCHEMA[f], _corpus(chunks), FakeModels(reranker=reranker), trace)
            out[f] = ([g["id"] for g in got], [(t["id"], t["status"], t["reserved_for"]) for t in trace])
        return out

    now = run()
    for name in ("TABLE_SLOT_FIELDS", "TABLE_CAP_FIELDS", "TOPIC_FIRST_FIELDS"):
        monkeypatch.setattr(sv2, name, set())
    assert run() == now


def test_trace_names_table_slots_and_the_table_cap():
    chunks, _ = _tables_case()
    for c in chunks:
        c.text += " results benchmark score"
    reranker = FakeReranker({"Table 3": 0.9, "Table 1": 0.8, "prose": 0.5, "Table 2": 0.1})
    trace: list[dict] = []
    got = sv2.retrieve("results", sv2.SUMMARY_SCHEMA["results"], _corpus(chunks), FakeModels(reranker=reranker), trace)
    by = {t["id"]: t for t in trace}
    assert {"t2a", "t2b"} <= {g["id"] for g in got}
    assert by["t2a"]["reserved_for"] == "table" and by["t3c"]["status"] == "table_cap"
    # a prose chunk plain packing would have kept lost its place to a table slot
    assert [t["id"][0] for t in trace if t["status"] == "displaced"] == ["p"]


# ─────────────────────────────────────────────
# Table admission to the rerank pool (FYP-128)
# ─────────────────────────────────────────────
FIXTURE_128 = json.loads((Path(__file__).parent.parent / "fixtures" / "packing_fyp128.json").read_text())


def _case128(paper: str, field: str):
    case = next(c for c in FIXTURE_128["cases"] if (c["paper"], c["field"]) == (paper, field))
    chunks = [_chunk(cid, c["text"], c["role"], c["type"], n) for n, (cid, c) in enumerate(case["chunks"].items())]
    pos = {c.id: n for n, c in enumerate(chunks)}
    return case, chunks, [pos[cid] for cid in case["order"]], pos


@pytest.mark.parametrize("field", ["results", "evaluation"])
def test_deepseek_admits_the_per_category_table_beside_the_crowding_windows(field):
    _, chunks, order, pos = _case128("deepseek", field)
    pool = order[: sv2.RERANK_POOL]
    assert pos["chunk_00051"] not in pool  # Table 4: nine Table 3 windows hold 9 of the 20 places
    assert sum(sv2.table_label(chunks[i]) == "Table 3" for i in pool) == 9
    new, admitted = sv2.admit_tables(pool, order, chunks, sv2.FIELD_ROLES[field])
    assert {chunks[i].id: label for i, label in admitted.items()} == {"chunk_00051": "Table 4"}
    assert len(new) == sv2.RERANK_POOL
    (out,) = set(pool) - set(new)
    assert sv2.table_label(chunks[out]) is None and out == [i for i in pool if sv2.table_label(chunks[i]) is None][-1]
    # Table 1 (multi-resolution modes) sits in a method section: not a table of these fields
    assert all(sv2.table_label(chunks[i]) != "Table 1" for i in new)


@pytest.mark.parametrize("field", ["results", "evaluation"])
def test_deepseek_packs_table_4_whole_and_keeps_the_main_system_window(field):
    case, chunks, _, pos = _case128("deepseek", field)
    ranked = [(pos[cid], score) for cid, score in case["ranked"]]
    chosen, _, reserved = sv2._pack(ranked, chunks, sv2.NUMERIC_CHUNK_BUDGET, **_complementary(field, chunks, ranked))
    ids = sorted(chunks[i].id for i, _ in chosen)
    assert ids == case["chosen"]
    assert reserved[pos["chunk_00051"]] == "table"  # one chunk: all six mode rows x nine categories
    assert "Gundam" in chunks[pos["chunk_00051"]].text and "Newspaper" in chunks[pos["chunk_00051"]].text
    assert "chunk_00048" in ids  # Table 3's DeepSeek-OCR Small / Base / Large rows stay in


@pytest.mark.parametrize(
    ("paper", "field"),
    [("attention", "results"), ("attention", "evaluation"), ("paper2video", "results"), ("paper2video", "evaluation")],
)
def test_pools_without_a_crowding_table_are_unchanged(paper, field):
    _, chunks, order, _ = _case128(paper, field)
    pool = order[: sv2.RERANK_POOL]
    assert sv2.admit_tables(pool, order, chunks, sv2.FIELD_ROLES[field]) == (pool, {})


def _crowded(extra_tables: int = 1, role: str = "results"):
    chunks = [_chunk(f"w{n}", f"Table 3: window {n}", ctype="table") for n in range(3)]
    chunks += [_chunk(f"p{n}", f"prose {n}") for n in range(2)]
    chunks += [_chunk(f"t{n}", f"Table {n + 4}: other", role=role, ctype="table") for n in range(extra_tables)]
    return chunks, list(range(len(chunks)))


def test_admit_tables_replaces_the_lowest_non_table_entry(monkeypatch):
    monkeypatch.setattr(sv2, "RERANK_POOL", 5)
    chunks, order = _crowded()
    new, admitted = sv2.admit_tables([0, 1, 2, 3, 4], order, chunks, ["results"])
    assert new == [0, 1, 2, 3, 5] and admitted == {5: "Table 4"}  # p1 out, every Table 3 window stays


def test_admit_tables_needs_a_crowding_table_and_a_field_section(monkeypatch):
    monkeypatch.setattr(sv2, "RERANK_POOL", 5)
    chunks, order = _crowded()
    assert sv2.admit_tables([0, 1, 3, 4], order, chunks, ["results"]) == ([0, 1, 3, 4], {})  # two windows: no crowding
    chunks, order = _crowded(role="method")
    assert sv2.admit_tables([0, 1, 2, 3, 4], order, chunks, ["results"]) == ([0, 1, 2, 3, 4], {})


def test_admit_tables_uses_free_room_and_stops_at_the_cap(monkeypatch):
    monkeypatch.setattr(sv2, "RERANK_POOL", 6)
    monkeypatch.setattr(sv2, "TABLE_ADMIT_MAX", 2)
    chunks, order = _crowded(extra_tables=3)
    new, admitted = sv2.admit_tables([0, 1, 2, 3], order, chunks, ["results"])
    assert new == [0, 1, 2, 3, 5, 6] and list(admitted) == [5, 6]  # free room: nothing leaves; the cap stops Table 6
    new, admitted = sv2.admit_tables([0, 1, 2, 3, 4, 7], order, chunks, ["results"])
    assert new == [0, 1, 2, 7, 5, 6]  # p1 then p0 leave; the pool stays at RERANK_POOL


def test_admit_tables_never_evicts_a_table_window(monkeypatch):
    monkeypatch.setattr(sv2, "RERANK_POOL", 3)
    chunks, order = _crowded()
    assert sv2.admit_tables([0, 1, 2], order, chunks, ["results"]) == ([0, 1, 2], {})


def _crowded_corpus():
    chunks = [
        _chunk(f"w{n}", f"Table 3: results score window {n} " + f"v{n} " * 20, ctype="table", n=n) for n in range(4)
    ]
    chunks += [_chunk("p0", "results score benchmark prose " + "a " * 20, n=4)]
    chunks += [_chunk("t4", "Table 4: per category breakdown " + "c " * 20, ctype="table", n=5)]
    chunks += [_chunk(f"x{n}", f"unrelated passage {n} " + "z " * 20, role="method", n=6 + n) for n in range(3)]
    return _corpus(chunks)


def _trace(field: str) -> tuple[list[dict], list[dict]]:
    reranker = FakeReranker({"Table 3": 0.9, "Table 4": 0.6, "prose": 0.5})
    trace: list[dict] = []
    got = sv2.retrieve(field, sv2.SUMMARY_SCHEMA[field], _crowded_corpus(), FakeModels(reranker=reranker), trace)
    return got, trace


def test_retrieve_traces_a_table_admission(monkeypatch):
    monkeypatch.setattr(sv2, "RERANK_POOL", 5)
    got, trace = _trace("results")
    by = {t["id"]: t for t in trace}
    assert by["t4"]["admitted_by"] == "table:Table 4" and by["t4"]["reserved_for"] == "table"
    assert "t4" in {g["id"] for g in got}
    assert len(trace) == sv2.RERANK_POOL


def test_only_table_slot_fields_run_table_admission(monkeypatch):
    calls: list[list[str]] = []
    real = sv2.admit_tables

    def spy(pool, order, chunks, roles):
        calls.append(list(roles))
        return real(pool, order, chunks, roles)

    monkeypatch.setattr(sv2, "admit_tables", spy)
    for field in sv2.SUMMARY_SCHEMA:
        calls.clear()
        _trace(field)
        assert calls == ([sv2.FIELD_ROLES[field]] if field in sv2.TABLE_SLOT_FIELDS else []), field
