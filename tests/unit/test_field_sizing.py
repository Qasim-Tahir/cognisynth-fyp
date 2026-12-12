"""
FYP-207, `plan/2`: the summary-wide word budget split over the fields by fact load (`fact_load`, `size_fields`,
`load_sizing`, `field_words`), with a floor and a ceiling, before any field is written. `plan/1` (the default)
keeps the FACT-PLAN-sized limits. The regression cases use the loads of five saved runs (2026-11-18 to 11-20,
`tests/fixtures/field_sizing_fyp207.json`, from `outputs/fyp207_replay/replay.py`); their reference-fact counts
only measure the sizes, they never size anything.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import pytest

import fact_plan as fp
import summarize_v2 as sv2
from tests.fixtures.fakes import FakeModels, StubLLM

FIXTURE = json.loads((Path(__file__).parents[1] / "fixtures" / "field_sizing_fyp207.json").read_text(encoding="utf-8"))
BUDGET = sv2.SUMMARY_WORD_SHARE * len(sv2.SUMMARY_SCHEMA)
TRAINING = (
    "[E1] (4 Experiments, p.5) We train with Adam for 100,000 steps on the Orbit corpus of 1.2M documents. "
    "We use a batch size of 512 and a learning rate of 1e-4 on 8 A100 GPUs."
)


@pytest.fixture
def plan2(monkeypatch):
    monkeypatch.setenv("V2_SUMMARY_CONTRACT", "plan/2")
    monkeypatch.delenv("V2_SUMMARY_WORD_BUDGET", raising=False)


# ── The split ───────────────────────────────────────────────────────────────
def test_the_budget_is_shared_by_load_above_the_floor():
    sizes = sv2.size_fields({"a": 2, "b": 4, "c": 10}, 600, floor=100, ceiling=1000)
    assert sizes == {"a": 100 + 300 * 2 // 16, "b": 100 + 300 * 4 // 16, "c": 100 + 300 * 10 // 16}
    assert sum(sizes.values()) <= 600


def test_a_capped_field_leaves_its_words_to_the_others():
    sizes = sv2.size_fields({"a": 1, "b": 1, "big": 98}, 900, floor=100, ceiling=400)
    assert sizes["big"] == 400
    assert sizes["a"] == sizes["b"] == 250  # the 500 left, split evenly by equal loads
    assert sum(sizes.values()) == 900


def test_a_budget_below_the_floors_gives_each_field_its_floor():
    assert sv2.size_fields({"a": 1, "b": 50}, 100, floor=95) == {"a": 95, "b": 95}
    assert sv2.size_fields({"a": 0, "b": 0}, 300, floor=100) == {"a": 150, "b": 150}  # no load: an even split


def test_the_load_is_the_plan_or_the_checklist_whichever_lists_more():
    plan = fp.build_plan("training", TRAINING)
    assert plan
    rows = "- [E6] Big — BLEU: 28.4; FLOPs: 2.3e19\n- [E6] Base — BLEU: 27.3\n"
    assert sv2.checklist_values(rows) == 3
    assert sv2.fact_load(plan, "") == len(plan) + sv2.LOAD_UNPLANNED
    assert sv2.fact_load((), rows * 9) == 27 + sv2.LOAD_UNPLANNED  # a field with no plan, many table values
    assert sv2.fact_load() == sv2.LOAD_UNPLANNED  # abstract, conclusion: room for what no plan lists


def test_an_inventory_plan_counts_alone_as_the_prompt_drops_the_checklist():
    fact = fp.PlannedFact(
        id="F1",
        requirement=fp.PAPER_FACT,
        priority="required",
        eid="E1",
        stage="",
        section="",
        subjects=(),
        quantities=(),
        text="Zephyr reaches 87.2 F1.",
    )
    rows = "- [E6] Big — BLEU: 28.4; FLOPs: 2.3e19\n" * 9
    assert sv2.fact_load([fact], rows) == 1 + sv2.LOAD_UNPLANNED


def test_load_sizing_records_the_split_and_a_field_run_keeps_the_other_shares():
    full = sv2.load_sizing(dict.fromkeys(sv2.SUMMARY_SCHEMA, 3), BUDGET)
    assert full["version"] == "plan/2" and full["budget"] == BUDGET
    assert set(full["sizes"]) == set(sv2.SUMMARY_SCHEMA) and sum(full["sizes"].values()) <= BUDGET
    one = sv2.load_sizing({"results": 30}, BUDGET)
    assert one["sizes"] == {"results": sv2.SUMMARY_WORD_SHARE}  # the others keep 190 each
    assert sv2.load_sizing({"results": 30}, 0)["budget"] == BUDGET  # growth off: still the default budget


# ── The limits ──────────────────────────────────────────────────────────────
def test_plan2_with_a_size_limits_every_field_and_says_so_in_the_prompt(plan2):
    spec = sv2.field_contract("abstract", words=116)
    assert (spec["version"], spec["max_words"], spec["max_sentences"]) == ("plan/2", 116, 6)
    assert "Write 3-6 sentences of plain prose and at most 116 words" in sv2.field_system("abstract", spec)
    training = sv2.field_contract("training", 2, words=100)
    assert (training["max_words"], training["max_sentences"]) == (100, 5)  # below the legacy 150: words moved
    big = sv2.field_contract("results", 2, words=380)
    assert (big["max_words"], big["max_sentences"]) == (380, 19)  # past plan/1's 260 / 10
    assert "at most 380 words" in big["length"]


def test_plan2_without_a_size_is_plan1(plan2, monkeypatch):
    sized = sv2.field_contract("training", 11)
    assert sv2.field_contract("abstract") == {}
    monkeypatch.setenv("V2_SUMMARY_CONTRACT", "plan/1")
    assert sv2.field_contract("training", 11) == {**sized, "version": "plan/1"}
    assert sv2.field_contract("abstract", words=116) == {}  # plan/1 ignores a size


def test_the_room_keeps_the_later_fields_sizes_and_shrinks_an_overrun():
    sizes = dict.fromkeys(sv2.SUMMARY_SCHEMA, 100) | {"results": 300}
    written = {"abstract": "word " * 160}  # 60 past its size
    room = sv2.summary_room(BUDGET, "problem", written, sizes)
    assert room == BUDGET - 160 - (sum(sizes.values()) - 200)
    assert (
        sv2.field_words(100, room) == 100
        and sv2.with_spare({"version": "plan/2", "max_words": 100}, room)["spare_words"] == room - 100
    )
    assert sv2.field_words(300, 120) == 120  # earlier fields wrote past theirs: the limit shrinks
    assert sv2.field_words(300, 10) == sv2.LOAD_FLOOR_WORDS  # ... never below the floor
    assert sv2.field_words(300, None) == 300  # budget off


def test_the_contract_record_holds_the_limits_under_plan2(plan2):
    spec = sv2.field_contract("abstract", words=116)
    record = sv2.contract_record("abstract", "One sentence here. Two sentences here. Three sentences.", spec)
    assert (record["version"], record["max_words"], record["max_sentences"], record["valid"]) == (
        "plan/2",
        116,
        6,
        True,
    )
    assert "max_words" not in sv2.contract_record("training", "One. Two.", {"version": "plan/1", "max_words": 9})


def test_a_long_abstract_is_cut_to_its_size(plan2):
    c = FIXTURE["sonnet_abstract"]
    spec = sv2.field_contract("abstract", words=c["size"])
    answer, cut = sv2.trim_to_length("abstract", c["draft"], (), spec)
    assert cut and sv2._words(answer) <= c["size"] < sv2._words(c["draft"])
    assert answer.startswith(sv2._answer_sentences(c["draft"])[0])  # head first: no plan


# ── The saved runs ──────────────────────────────────────────────────────────
@pytest.mark.parametrize("run", sorted(FIXTURE["runs"]))
def test_the_saved_runs_limits_follow_their_fact_load(run):
    fields = FIXTURE["runs"][run]
    sizes = sv2.load_sizing({f: x["load"] for f, x in fields.items()}, BUDGET)["sizes"]
    assert BUDGET - len(fields) <= sum(sizes.values()) <= BUDGET  # the same budget, moved, not grown
    assert all(sv2.LOAD_FLOOR_WORDS <= w <= sv2.LOAD_CEILING_WORDS for w in sizes.values())
    refs = [x["reference_facts"] for x in fields.values()]
    # plan/1's limits, a field without limits counted at the words it took
    old = [x["plan1_limit"] or x["plan1_words"] for x in fields.values()]
    assert statistics.correlation(list(sizes.values()), refs) > statistics.correlation(old, refs)


def test_lora_results_gets_the_most_words():
    fields = FIXTURE["runs"]["lora"]
    sizes = sv2.load_sizing({f: x["load"] for f, x in fields.items()}, BUDGET)["sizes"]
    assert max(sizes, key=sizes.__getitem__) == "results" and sizes["results"] == sv2.LOAD_CEILING_WORDS
    assert sizes["training"] > fields["training"]["plan1_limit"]  # 7 of its facts had 150 words
    assert all(sizes[f] < 130 for f in ("abstract", "contributions", "implications", "conclusion"))


# ── main() ──────────────────────────────────────────────────────────────────
GRAPH = {
    "title": "Zephyr",
    "chunks": [
        {
            "id": "c0",
            "order": 0,
            "text": "We present Zephyr, a gated encoder for long documents.",
            "section": "Abstract",
            "role": "abstract",
            "type": "text",
            "pages": [1],
        },
        {
            "id": "c1",
            "order": 1,
            "text": TRAINING.split(") ", 1)[1],
            "section": "4 Experiments",
            "role": "experiments",
            "type": "text",
            "pages": [5],
        },
    ],
}


def run_main(monkeypatch, tmp_path, *extra: str) -> tuple[dict, StubLLM]:
    monkeypatch.setattr(sv2, "Models", lambda use_rerank=True: FakeModels())
    llm = StubLLM(
        {"text": "Zephyr is trained with Adam for 100,000 steps [E1].", "RowVerdicts": sv2.RowVerdicts(verdicts=[])}
    )
    monkeypatch.setattr(sv2, "LLM", lambda purpose: llm)
    graph, dbg = tmp_path / "g.json", tmp_path / "d.json"
    graph.write_text(json.dumps(GRAPH))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "summarize_v2.py",
            "--saved-graph",
            str(graph),
            "--output",
            str(tmp_path / "s.md"),
            "--debug-output",
            str(dbg),
            "--no-graph",
            *extra,
        ],
    )
    sv2.main()
    return json.loads(dbg.read_text()), llm


def test_main_sizes_the_fields_before_writing_and_records_it(plan2, monkeypatch, tmp_path):
    debug, llm = run_main(monkeypatch, tmp_path, "--field", "training")
    sizing = debug["field_sizing"]
    assert debug["summary_contract"] == "plan/2" and set(sizing["sizes"]) == {"training"}
    size = sizing["sizes"]["training"]
    assert sizing["loads"]["training"] >= sv2.LOAD_UNPLANNED and size == sv2.SUMMARY_WORD_SHARE
    assert debug["field_contexts"]["training"]["contract"]["max_words"] == size
    assert f"at most {size} words" in llm.calls[0]["system"]


def test_main_under_plan1_records_no_sizing(monkeypatch, tmp_path):
    monkeypatch.setenv("V2_SUMMARY_CONTRACT", "plan/1")
    debug, _ = run_main(monkeypatch, tmp_path, "--field", "training")
    assert debug["summary_contract"] == "plan/1" and debug["field_sizing"] is None
    assert "max_words" not in debug["field_contexts"]["training"]["contract"]


def test_plan_write_order_runs_low_load_fields_first_and_keeps_canonical_ties():
    schema = {"abstract": "A?", "results": "R?", "conclusion": "C?", "architecture": "Ar?"}
    loads = {"abstract": 2, "results": 20, "conclusion": 2, "architecture": 14}
    assert [name for name, _ in sv2.plan_write_order(schema, loads)] == [
        "abstract",
        "conclusion",
        "architecture",
        "results",
    ]


def test_main_strict_complete_exits_nonzero_when_a_field_fails(plan2, monkeypatch, tmp_path):
    from llm_client import LLMUnavailable

    monkeypatch.setattr(sv2, "Models", lambda use_rerank=True: FakeModels())
    llm = StubLLM({"text": LLMUnavailable("quota exhausted")})
    monkeypatch.setattr(sv2, "LLM", lambda purpose: llm)
    graph, dbg = tmp_path / "g.json", tmp_path / "d.json"
    graph.write_text(json.dumps(GRAPH))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "summarize_v2.py",
            "--saved-graph",
            str(graph),
            "--output",
            str(tmp_path / "s.md"),
            "--debug-output",
            str(dbg),
            "--no-graph",
            "--field",
            "training",
            "--strict-complete",
        ],
    )
    with pytest.raises(SystemExit, match="training"):
        sv2.main()
    assert json.loads(dbg.read_text())["completion"]["state"] == "incomplete"
