"""The paper-wide fact inventory (docs/design/fact_inventory.md, 2026-11-16): one extraction pass lists the
paper's facts, each is verified against its source passage, and a field's FACT PLAN is built from the verified
facts whose passage is in its evidence. Scripted `StubLLM`, synthetic passages, no network."""

from __future__ import annotations

from dataclasses import replace

import pytest

import fact_inventory as fi
import fact_plan as fp
import summarize_v2 as sv2
from llm_client import LLMUnavailable
from tests.fixtures.fakes import StubLLM

PASSAGES = [
    {
        "id": "c0",
        "section": "Abstract",
        "page": "p.1",
        "type": "text",
        "role": "abstract",
        "text": "We present Zephyr, a gated encoder for long documents.",
    },
    {
        "id": "c1",
        "section": "3 Method > 3.1 Gate",
        "page": "p.3",
        "type": "text",
        "role": "method",
        "text": "The Zephyr gate pools the keys and applies a sigmoid. Zephyr-L has 65 million parameters and "
        "24 layers.",
    },
    {
        "id": "c2",
        "section": "4 Experiments",
        "page": "p.5",
        "type": "text",
        "role": "experiments",
        "text": "We train with Adam for 100,000 steps on the Orbit corpus of 1.2M documents.",
    },
    {
        "id": "c3",
        "section": "5 Results",
        "page": "p.6",
        "type": "table",
        "role": "results",
        "text": "Table 2: F1 on Orbit. Zephyr-L 91.4 | Kestrel 89.3 | Zephyr-S 88.0",
    },
    {
        "id": "c4",
        "section": "5 Results",
        "page": "p.6",
        "type": "picture",
        "role": "results",
        "text": "[RESULT_CHART] A bar chart of F1 scores.",
    },
    {
        "id": "c5",
        "section": "References",
        "page": "p.9",
        "type": "text",
        "role": "references",
        "text": "[1] Kestrel: a recurrent encoder. 2019.",
    },
    {
        "id": "c6",
        "section": "A Extra Results",
        "page": "p.11",
        "type": "text",
        "role": "appendix",
        "text": "Without the gate, Zephyr-L drops to 87.2 F1 on Orbit.",
    },
]
QUESTIONS = {
    "architecture": "How is the model built?",
    "training": "How is it trained?",
    "results": "What are the main results?",
    "comparisons": "How does it compare?",
}


def fact(text: str, source: str, fields: list[str], importance: int = 1) -> fi.ExtractedFact:
    return fi.ExtractedFact(text=text, source=source, fields=fields, importance=importance)


def reply(*facts: fi.ExtractedFact) -> fi.ExtractedFacts:
    return fi.ExtractedFacts(facts=list(facts))


def extract(llm, tmp_path, **kw):
    return fi.extract(
        PASSAGES,
        llm,
        QUESTIONS,
        title="Zephyr",
        unsupported=sv2.unsupported_numbers,
        cache_dir=tmp_path / "cache",
        **kw,
    )


GOOD = [
    fact("Zephyr-L has 65 million parameters and 24 layers.", "c1", ["architecture"]),
    fact("Zephyr is trained with Adam for 100,000 steps on the Orbit corpus of 1.2M documents.", "c2", ["training"]),
    fact("On Orbit, Zephyr-L reaches 91.4 F1 against 89.3 for Kestrel.", "c3", ["results", "comparisons"]),
    fact("Without the gate, Zephyr-L drops to 87.2 F1 on Orbit.", "c6", ["comparisons"], 2),
]


# ── The "paper" claim: values and names ──────────────────────────────────
def test_a_paper_claim_lists_the_values_and_names_of_the_sentence():
    claim = fp.paper_claim("On Orbit, Zephyr-L reaches 91.4 F1 against 89.3 for Kestrel.")
    assert claim.kind == "fact"
    assert {"91.4", "89.3", "Zephyr-L", "Orbit", "Kestrel"} <= set(claim.anchors)
    assert claim.parts == claim.anchors


def test_a_paper_claim_skips_table_and_section_numbers():
    claim = fp.paper_claim("Table 2 and Section 5.1 report that Zephyr-L reaches 91.4 F1.")
    assert "91.4" in claim.anchors and "2" not in claim.anchors and "5.1" not in claim.anchors


def planned(text: str, eid: str = "E1") -> fp.PlannedFact:
    return fp.PlannedFact(
        "F1", fp.PAPER_FACT, "required", eid, "Results", "5 Results", (), (), text, claim=fp.paper_claim(text)
    )


def test_an_answer_states_a_paper_fact_with_every_value_and_name_and_its_citation():
    f = planned("On Orbit, Zephyr-L reaches 91.4 F1 against 89.3 for Kestrel.")
    whole = fp.check_fact(f, ["Zephyr-L reaches 91.4 F1 on Orbit, while Kestrel reaches 89.3 [E1]."])
    assert whole.status == "written"
    head = fp.check_fact(f, ["Zephyr-L reaches 91.4 F1 on Orbit [E1]."])
    assert head.status == "partial"  # the baseline and its value are missing
    assert {f.parts[i] for i in head.matched} >= {"91.4", "Zephyr-L", "Orbit"}
    assert fp.check_fact(f, ["The model is trained for 91.4 hours [E1]."]).status == "missing"
    assert (
        fp.check_fact(f, ["Zephyr-L reaches 91.4 F1 on Orbit, while Kestrel reaches 89.3 [E4]."]).status
        == "misattributed"
    )  # the right content with another passage's id


@pytest.mark.parametrize(
    "answer",
    [
        "Zephyr-L has 65M parameters and 24 layers [E1].",
        "Zephyr-L has 65,000,000 parameters across 24 layers [E1].",
        "Zephyr-L has 65 million parameters in 24 layers [E1].",
    ],
)
def test_a_value_is_matched_by_quantity_not_by_spelling(answer):
    f = planned("Zephyr-L has 65 million parameters and 24 layers.")
    assert fp.check_fact(f, [answer]).status == "written"


def test_a_paper_fact_without_values_or_names_is_checked_on_its_key_words():
    f = planned("the gate pools the keys and applies a sigmoid to obtain mixing weights.")
    assert f.claim.anchors == () and len(f.parts) == 1
    assert fp.check_fact(f, ["The gate pools keys, then a sigmoid gives the mixing weights [E1]."]).status == "written"
    assert fp.check_fact(f, ["The encoder uses attention [E1]."]).status == "missing"


def test_the_plan_prompt_shows_a_paper_fact_as_its_whole_sentence():
    text = (
        "On the Orbit benchmark of long legal and scientific documents, Zephyr-L reaches 91.4 F1 against 89.3 "
        "for the recurrent Kestrel baseline, and the smaller Zephyr-S reaches 88.0 F1 with half the layers."
    )
    assert len(text) > fp.PROMPT_TEXT_CHARS
    block = fp.plan_prompt([planned(text, "E3")])
    assert f"- F1 [E3] Results: {text}" in block
    assert "every value" in block and "baseline" in block


# ── Batches ──────────────────────────────────────────────────────────────
def test_batches_keep_passages_whole_and_leave_out_pictures_and_references():
    groups = fi.batches(PASSAGES, max_chars=200)
    ids = [[p["id"] for p in g] for g in groups]
    assert [i for g in ids for i in g] == ["c0", "c1", "c2", "c3", "c6"]  # document order, c4 / c5 left out
    assert len(groups) > 1 and all(sum(len(p["text"]) for p in g) <= 200 or len(g) == 1 for g in groups)
    assert fi.batches(PASSAGES, max_chars=10**6) == [[p for p in PASSAGES if p["id"] not in ("c4", "c5")]]


# ── Verification ─────────────────────────────────────────────────────────
PAPER = "\n".join(p["text"] for p in PASSAGES)


@pytest.mark.parametrize(
    "text, source, reason",
    [
        ("Zephyr-L has 65 million parameters and 24 layers.", "c1", ""),
        ("Zephyr-L has 70 million parameters.", "c1", "number"),  # a value the passage does not give
        ("Falcon-XL has 65 million parameters and 24 layers.", "c1", "name"),  # a name the paper never uses
        ("Zephyr-L reaches 91.4 F1 on Orbit.", "c2", "number"),  # the wrong passage
        ("The decoder is distilled from a larger teacher over several curriculum phases.", "c1", "passage"),
    ],
)
def test_a_fact_is_verified_against_its_passage(text, source, reason):
    src = next(p["text"] for p in PASSAGES if p["id"] == source)
    got = fi.verify(text, src, PAPER, sv2.unsupported_numbers)
    assert (reason in got) if reason else got == ""


# ── Extraction ───────────────────────────────────────────────────────────
def test_extract_keeps_the_verified_facts_and_records_the_rejected_ones(tmp_path):
    llm = StubLLM(
        {
            "ExtractedFacts": reply(
                *GOOD,
                fact("Zephyr-L has 70 million parameters.", "c1", ["architecture"]),
                fact("Zephyr-L reaches 91.4 F1 on Orbit.", "c9", ["results"]),  # an unknown passage id
                fact("Zephyr-L has 24 layers.", "c1", ["speed"]),  # an unknown field
            )
        }
    )
    inv = extract(llm, tmp_path)
    assert [f.id for f in inv["facts"]] == ["P1", "P2", "P3", "P4", "P5"]
    assert inv["facts"][0].chunk_id == "c1" and inv["facts"][2].fields == ("results", "comparisons")
    assert inv["facts"][4].chunk_id == "c3" and inv["facts"][4].resourced  # re-anchored to the passage that holds it
    assert [r["reason"].split(":")[0] for r in inv["rejected"]] == ["number", "field"]
    assert inv["calls"] == 1 and inv["version"] == fi.PROMPT_VERSION and not inv["cached"]
    prompt = llm.prompts("ExtractedFacts")[0]
    assert "[c1]" in prompt and "[c6]" in prompt and "[c4]" not in prompt and "[c5]" not in prompt
    assert all(q in prompt for q in QUESTIONS.values())


def test_a_fact_pointing_at_the_wrong_passage_is_moved_to_the_one_that_states_it(tmp_path):
    llm = StubLLM(
        {
            "ExtractedFacts": reply(
                fact("On Orbit, Zephyr-L reaches 91.4 F1 against 89.3 for Kestrel.", "c2", ["results"])
            )
        }
    )
    (f,) = extract(llm, tmp_path)["facts"]
    assert f.chunk_id == "c3" and f.resourced


def test_a_repeated_fact_is_kept_once_with_both_fields(tmp_path):
    llm = StubLLM(
        {
            "ExtractedFacts": reply(
                fact("Zephyr-L has 65 million parameters and 24 layers.", "c1", ["architecture"]),
                fact("Zephyr-L has 24 layers and 65 million parameters.", "c1", ["training"], 2),
            )
        }
    )
    (f,) = extract(llm, tmp_path)["facts"]
    assert f.fields == ("architecture", "training") and f.importance == 1


def test_one_call_per_batch_and_a_failed_batch_does_not_stop_the_rest(tmp_path, monkeypatch):
    monkeypatch.setenv(fi.BATCH_ENV, "200")
    n = len(fi.batches(PASSAGES, 200))

    def first_batch_fails(prompt, images):  # the batch that holds the abstract never gets an answer
        return LLMUnavailable("overloaded") if "[c0]" in prompt else reply(*GOOD)

    llm = StubLLM({"ExtractedFacts": first_batch_fails})
    inv = extract(llm, tmp_path)
    assert inv["calls"] == n + 1 and len(llm.calls) == n + 1  # the failed batch is asked once more at the end
    assert [b["batch"] for b in inv["failed_batches"]] == [1]
    assert {f.chunk_id for f in inv["facts"]} <= {"c1", "c2", "c3", "c6"} and inv["facts"]
    # an incomplete inventory is not cached: the next run asks again
    again = extract(StubLLM({"ExtractedFacts": reply(*GOOD)}), tmp_path)
    assert not again["cached"] and again["calls"] == n


def test_a_batch_that_fails_once_is_read_on_the_second_pass(tmp_path, monkeypatch):
    monkeypatch.setenv(fi.BATCH_ENV, "200")
    n = len(fi.batches(PASSAGES, 200))
    llm = StubLLM({"ExtractedFacts": [LLMUnavailable("overloaded"), reply(*GOOD)]})
    inv = extract(llm, tmp_path)
    assert inv["failed_batches"] == [] and inv["calls"] == n + 1
    assert extract(StubLLM({}), tmp_path)["cached"]  # complete, so it is cached


def test_the_inventory_is_cached_by_passages_prompt_and_model(tmp_path):
    first = extract(StubLLM({"ExtractedFacts": reply(*GOOD)}), tmp_path)
    silent = StubLLM({})
    second = extract(silent, tmp_path)
    assert second["cached"] and silent.calls == [] and second["facts"] == first["facts"]
    changed = [dict(p, text=p["text"] + " More.") if p["id"] == "c2" else p for p in PASSAGES]
    third = fi.extract(
        changed,
        StubLLM({"ExtractedFacts": reply(*GOOD)}),
        QUESTIONS,
        title="Zephyr",
        unsupported=sv2.unsupported_numbers,
        cache_dir=tmp_path / "cache",
    )
    assert not third["cached"]


def test_the_cache_can_be_switched_off(tmp_path, monkeypatch):
    monkeypatch.setenv(fi.CACHE_ENV, "off")
    extract(StubLLM({"ExtractedFacts": reply(*GOOD)}), tmp_path)
    assert not extract(StubLLM({"ExtractedFacts": reply(*GOOD)}), tmp_path)["cached"]
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize("value, on", [("", True), ("off", False), ("on", True)])
def test_the_inventory_is_on_unless_set_off(monkeypatch, value, on):
    monkeypatch.setenv(fi.MODE_ENV, value)
    assert fi.enabled() is on


def test_the_inventory_is_on_by_default(monkeypatch):
    monkeypatch.delenv(fi.MODE_ENV, raising=False)  # Step 2.1 (2026-12-06)
    assert fi.enabled() is True


def test_an_unknown_mode_is_an_error(monkeypatch):
    monkeypatch.setenv(fi.MODE_ENV, "maybe")
    with pytest.raises(ValueError, match=fi.MODE_ENV):
        fi.enabled()


# ── A field's plan ───────────────────────────────────────────────────────
def evidence_of(ids: list[str]) -> tuple[str, dict]:
    chunks = [p for p in PASSAGES if p["id"] in ids]
    return sv2.build_evidence(chunks, [], [])


def inventory(tmp_path) -> list[fi.InventoryFact]:
    return extract(StubLLM({"ExtractedFacts": reply(*GOOD)}), tmp_path)["facts"]


def primary_in(facts: list[fi.InventoryFact], field_name: str) -> list[fi.InventoryFact]:
    """The facts with `field_name` moved to the front of their fields: a fact is required only in its first
    field (Step 2.1), so a test of one field's plan makes that field every fact's first."""
    return [
        replace(f, fields=(field_name, *(x for x in f.fields if x != field_name))) if field_name in f.fields else f
        for f in facts
    ]


def test_a_field_plan_holds_the_fields_facts_whose_passage_is_in_the_evidence(tmp_path):
    facts = primary_in(inventory(tmp_path), "comparisons")
    evidence, ids = evidence_of(["c1", "c3", "c6"])
    plan = fi.field_plan("comparisons", evidence, ids, facts)
    assert [(f.id, f.eid, f.priority, f.requirement) for f in plan] == [
        ("F1", "E2", "required", fp.PAPER_FACT),
        ("F2", "E3", "required", fp.PAPER_FACT),
    ]
    assert plan[0].text.startswith("On Orbit") and plan[0].stage == "5 Results" and plan[0].claim.kind == "fact"
    assert fi.field_plan("training", evidence, ids, facts) == []  # its passage (c2) is not in the evidence
    assert fi.field_plan("conclusion", evidence, ids, facts) == []


def test_a_field_plan_orders_by_importance_and_caps_the_required_facts(tmp_path):
    many = [
        fi.InventoryFact(
            f"P{i}", f"Zephyr-L variant {i} reaches 9{i}.4 F1 on Orbit.", ("results",), "c3", 2 if i % 2 else 1
        )
        for i in range(20)
    ]
    evidence, ids = evidence_of(["c3"])
    plan = fi.field_plan("results", evidence, ids, many)
    required = [f for f in plan if f.priority == "required"]
    assert len(required) == fp.PLAN_MAX_REQUIRED and len(plan) == fp.PLAN_MAX_REQUIRED + fp.PLAN_MAX_OPTIONAL
    assert [f.id for f in plan] == [f"F{i}" for i in range(1, len(plan) + 1)]
    assert "variant 0 " in plan[0].text and "variant 2 " in plan[1].text  # the importance-1 facts first


def test_verify_keeps_a_fact_whose_value_the_passage_gives_with_a_minus_sign():
    """Freehand: 33 of 44 rejected facts quoted a signed or ranged value ("-3.8 pp", "30%-74%") correctly."""
    passage = "Restoring Codex's prompt and tools drops accuracy significantly on ALE (-3.8 pp, 95% CI [-7.6, -0.5])."
    text = "Restoring Codex's prompt and tools drops accuracy on ALE by 3.8 pp, 95% CI -7.6 to -0.5."
    assert fi.verify(text, passage, passage, sv2.unsupported_numbers) == ""
    assert fi.verify(text.replace("3.8", "4.8"), passage, passage, sv2.unsupported_numbers).startswith("number")


def test_a_field_plan_spreads_its_required_facts_over_sections():
    """Freehand, comparisons: 12 per-round rows of one appendix table took every required slot, ahead of the
    less important harness table (Table 1) the field is about."""
    rows = [
        fi.InventoryFact(f"P{i}", f"Zephyr-L round {i} reaches 9{i % 10}.{i} F1 on Orbit.", ("comparisons",), "c6", 1)
        for i in range(14)
    ]
    table = [
        fi.InventoryFact(f"T{i}", f"Kestrel variant {i} has 8{i}.5 F1 on Orbit.", ("comparisons",), "c3", 2)
        for i in range(6)
    ]
    evidence, ids = evidence_of(["c3", "c6"])
    plan = fi.field_plan("comparisons", evidence, ids, rows + table)
    required = [f for f in plan if f.priority == "required"]
    assert len(required) == fp.PLAN_MAX_REQUIRED
    assert [f.section for f in required].count("A Extra Results") == fp.PLAN_MAX_REQUIRED // 2  # half the slots
    assert sum("Kestrel variant" in f.text for f in required) == 6
    assert "round 0 " in required[0].text and "Kestrel variant 0 " in required[6].text  # importance order kept
    # Fewer facts elsewhere than free slots: the rows fill what is left.
    four = fi.field_plan("comparisons", evidence, ids, rows + table[:4])
    assert [f.section for f in four if f.priority == "required"].count("A Extra Results") == 8
    # The cap never leaves a slot empty: with one section only, the plan is the first 12 in order.
    alone = fi.field_plan("comparisons", evidence, ids, rows)
    assert [f.text for f in alone if f.priority == "required"] == [
        f"Zephyr-L round {i} reaches 9{i % 10}.{i} F1 on Orbit." for i in range(12)
    ]


def test_sources_lists_a_fields_own_facts_passages_first_then_most_important_first(tmp_path):
    facts = inventory(tmp_path)
    # c6's fact is comparisons' own (importance 2); c3's is a results fact (importance 1) that also names it.
    assert fi.sources(facts, "comparisons") == ["c6", "c3"]
    assert fi.sources(facts, "results") == ["c3"]
    assert fi.sources(facts, "abstract") == []


def test_sources_do_not_let_other_fields_facts_crowd_out_a_fields_own():
    """Freehand: 14 fact-source slots went to results facts that also name comparisons, so none of the
    comparisons field's own facts (its harness table) reached its evidence, and its plan had one required fact."""

    def f(i: int, fields: tuple[str, ...], importance: int, chunk: str) -> fi.InventoryFact:
        return fi.InventoryFact(f"P{i}", f"Fact {i} states 9{i}.5 points.", fields, chunk, importance)

    borrowed = [f(i, ("results", "comparisons"), 1, f"r{i}") for i in range(20)]
    own = [f(30, ("comparisons", "architecture"), 2, "table1"), f(31, ("comparisons",), 1, "related")]
    order = fi.sources(borrowed + own, "comparisons")
    assert order[:2] == ["related", "table1"]  # the field's own facts, the more important first
    assert order[2:] == [f"r{i}" for i in range(20)]
    share = int(28 * sv2.FACT_SOURCE_SHARE)  # what `retrieve` admits under the Gemini policy
    assert "table1" in order[:share]
    assert fi.sources(borrowed + own, "architecture")[0] == "table1"  # another field's facts still count


# ── The writer prompt ────────────────────────────────────────────────────
def test_the_writer_prompt_takes_its_plan_from_the_inventory(tmp_path):
    facts = inventory(tmp_path)
    evidence, ids = evidence_of(["c1", "c2", "c3"])
    user, system, plan, _ = sv2.field_prompt(
        "training", QUESTIONS["training"], "Zephyr", "Zephyr", evidence, inventory=facts, ids=ids
    )
    assert [f.requirement for f in plan] == [fp.PAPER_FACT]
    assert "FACT PLAN" in user and "trained with Adam for 100,000 steps on the Orbit corpus of 1.2M documents" in user
    assert "at most" in system  # the limits grow with the plan


def test_a_field_without_inventory_facts_keeps_the_cue_word_plan(tmp_path):
    facts = inventory(tmp_path)
    evidence, ids = evidence_of(["c1", "c2", "c3"])
    with_inv = sv2.field_prompt(
        "evaluation", "How is it evaluated?", "Zephyr", "Zephyr", evidence, inventory=facts, ids=ids
    )
    without = sv2.field_prompt("evaluation", "How is it evaluated?", "Zephyr", "Zephyr", evidence)
    assert with_inv == without


def test_a_free_field_with_inventory_facts_gets_limits_sized_for_them(tmp_path):
    facts = [
        fi.InventoryFact(f"P{i}", f"Zephyr-L variant {i} reaches 9{i}.4 F1 on Orbit.", ("conclusion",), "c3", 1)
        for i in range(5)
    ]
    evidence, ids = evidence_of(["c3"])
    _, system, plan, _ = sv2.field_prompt(
        "conclusion", "What does the paper conclude?", "Zephyr", "Zephyr", evidence, inventory=facts, ids=ids
    )
    assert len(plan) == 5
    spec = sv2.writer_contract("conclusion", plan)
    assert spec["max_words"] == sv2.PLAN_WORDS_BASE + sv2.PLAN_WORDS_PER_ITEM * 5 and "at most 130 words" in system


def test_answer_field_records_inventory_coverage(tmp_path):
    facts = primary_in(inventory(tmp_path), "comparisons")
    evidence, ids = evidence_of(["c1", "c3", "c6"])
    answer = (
        "On Orbit, Zephyr-L reaches 91.4 F1 while Kestrel reaches 89.3 [E2]. Without the gate, Zephyr-L drops "
        "to 87.2 F1 on Orbit [E3]."
    )
    out, info = sv2.answer_field(
        "comparisons",
        QUESTIONS["comparisons"],
        "Zephyr",
        "Zephyr",
        evidence,
        StubLLM({"text": answer}),
        verify=False,
        inventory=facts,
        ids=ids,
    )
    assert "91.4" in out and "87.2" in out
    assert [f["requirement"] for f in info["fact_plan"]] == [fp.PAPER_FACT, fp.PAPER_FACT]
    assert info["fact_coverage"]["required"]["kept"] == ["F1", "F2"]


# ── Values in a table, words in the prose ────────────────────────────────
SPLIT = [
    {
        "id": "t1",
        "section": "5 Results",
        "page": "p.6",
        "type": "text",
        "role": "results",
        "text": "In the arena evaluation, Zephyr-L attains the highest pairwise winning rate among all baselines.",
    },
    {
        "id": "t2",
        "section": "5 Results",
        "page": "p.6",
        "type": "table",
        "role": "results",
        "text": "Table 3: Arena. Zephyr-L 17.0% | Kestrel 2.0% | Human 50.0%",
    },
    {
        "id": "t3",
        "section": "5 Results",
        "page": "p.7",
        "type": "text",
        "role": "results",
        "text": "Removing the gate lowers localisation accuracy from 0.633 to 0.084, so the gate is a key visual cue "
        "that guides attention and supports accurate grounding of the content the reader is shown.",
    },
]


def test_a_fact_whose_value_is_in_a_table_and_whose_words_are_in_the_text_is_kept(tmp_path):
    llm = StubLLM(
        {
            "ExtractedFacts": reply(
                fact(
                    "In the arena evaluation, Zephyr-L attains the highest pairwise winning rate of 17.0% among all "
                    "baselines.",
                    "t1",
                    ["results"],
                ),
                fact(
                    "In the arena evaluation, Zephyr-L attains the highest pairwise winning rate of 19.5% among all "
                    "baselines.",
                    "t1",
                    ["results"],
                ),
            )
        }
    )
    inv = fi.extract(
        SPLIT, llm, QUESTIONS, title="Zephyr", unsupported=sv2.unsupported_numbers, cache_dir=tmp_path / "cache"
    )
    (kept,) = inv["facts"]
    assert kept.chunk_id == "t2" and kept.resourced  # filed under the passage that holds the value
    assert [r["reason"].split(":")[0] for r in inv["rejected"]] == ["number"]  # 19.5 is in no passage


def test_a_passage_that_holds_the_values_needs_fewer_of_the_words():
    text = (
        "In the localisation ablation, the variant without the gate reaches 0.084 accuracy against 0.633 for "
        "the complete system."
    )
    src = SPLIT[2]["text"]
    assert fi._passage_share(text, src) < fi.MIN_PASSAGE_SHARE
    assert fi.verify(text, src, src, sv2.unsupported_numbers) == ""
    assert "passage" in fi.verify(
        text.replace("0.084", "low").replace("0.633", "high"), src, src, sv2.unsupported_numbers
    )


def test_the_extraction_prompt_asks_for_every_field_of_the_summary():
    prompt = fi.extraction_prompt("Zephyr", QUESTIONS, fi.batches(PASSAGES, 10**6)[0])
    for topic in ("problem", "prior", "core idea", "reason", "limitations"):
        assert topic in prompt


def test_a_passage_id_written_with_its_brackets_is_the_same_passage(tmp_path):
    llm = StubLLM(
        {"ExtractedFacts": reply(fact("Zephyr-L has 65 million parameters and 24 layers.", "[c1]", ["architecture"]))}
    )
    inv = extract(llm, tmp_path)
    (f,) = inv["facts"]
    assert f.chunk_id == "c1" and not f.resourced
    assert inv["batches"] == [{"passages": 5, "listed": 1, "kept": 1}]


def test_a_field_without_a_contract_plans_fewer_required_facts(tmp_path):
    """Abstract, contributions or conclusion restate the paper: five required facts keep them near their
    usual length, while a contract field (results) may keep twelve."""
    many = [
        fi.InventoryFact(
            f"P{i}", f"Zephyr-L variant {i} reaches 9{i}.4 F1 on Orbit.", ("results", "conclusion"), "c3", 1
        )
        for i in range(10)
    ]
    evidence, ids = evidence_of(["c3"])
    _, _, results, _ = sv2.field_prompt(
        "results", "What are the results?", "Zephyr", "Zephyr", evidence, inventory=many, ids=ids
    )
    _, _, conclusion, _ = sv2.field_prompt(
        "conclusion",
        "What does the paper conclude?",
        "Zephyr",
        "Zephyr",
        evidence,
        inventory=primary_in(many, "conclusion"),
        ids=ids,
    )
    assert sum(f.priority == "required" for f in results) == 10
    assert sum(f.priority == "required" for f in conclusion) == fp.STATEMENT_MAX_REQUIRED
    assert len(conclusion) == 10  # the rest are optional
    assert sv2.writer_contract("conclusion", conclusion)["max_words"] == (
        sv2.PLAN_WORDS_BASE + sv2.PLAN_WORDS_PER_ITEM * fp.STATEMENT_MAX_REQUIRED
    )


# ── Found on the first live run (Paper2Video, 2026-11-17) ───────────────────
def test_a_column_header_abbreviation_does_not_end_a_sentence():
    answer = (
        "Zephyr-L has an Avg. Duration(s) of 234.36 and an Acc. Detail of 0.842 on Orbit [E1]. Kestrel is slower [E2]."
    )
    assert len(sv2._answer_sentences(answer)) == 2
    f = planned("Zephyr-L has an Avg. Duration(s) of 234.36 on Orbit.")
    assert fp.check_fact(f, sv2._answer_sentences(answer)).status == "written"  # the value keeps its citation


def test_with_inventory_facts_the_row_checklist_is_left_out_of_the_prompt():
    """The checklist and the plan both ask for table values; together the writer listed whole rows and skipped
    the findings. The inventory's facts already hold the rows the paper discusses."""
    table = {
        "id": "t9",
        "section": "5 Results",
        "page": "p.6",
        "type": "table",
        "role": "results",
        "text": "Table 2: F1 on Orbit\nColumns: Method | F1\nHumanMade — F1: 95.0\nKestrel — F1: 89.3\n"
        "Zephyr w/o gate — F1: 87.2\nZephyr — F1: 91.4",
    }
    evidence, ids = sv2.build_evidence([PASSAGES[1], table], [], [])
    facts = [
        fi.InventoryFact(
            "P1", "Zephyr reaches 91.4 F1 on Orbit against 95.0 for the HumanMade row.", ("results",), "t9", 1
        )
    ]
    plain, *_ = sv2.field_prompt("results", QUESTIONS["results"], "Zephyr", "Zephyr", evidence)
    assert "CHECKLIST" in plain
    user, _, plan, _ = sv2.field_prompt(
        "results", QUESTIONS["results"], "Zephyr", "Zephyr", evidence, inventory=facts, ids=ids
    )
    assert [f.requirement for f in plan] == [fp.PAPER_FACT] and "CHECKLIST" not in user and "FACT PLAN" in user


def test_the_plan_prompt_says_paper_facts_are_a_floor():
    block = fp.plan_prompt([planned("Zephyr-L has 65 million parameters and 24 layers.")])
    assert "answer the rest of the question" in block


def test_a_numeric_field_plans_the_facts_with_values_first():
    facts = [
        fi.InventoryFact(
            "P1", "Experiments show that Zephyr-L is more faithful than existing baselines.", ("results",), "c1", 1
        ),
        fi.InventoryFact("P2", "On Orbit, Zephyr-L reaches 91.4 F1 against 89.3 for Kestrel.", ("results",), "c3", 1),
        fi.InventoryFact("P3", "Zephyr-L has 65 million parameters and 24 layers.", ("results",), "c1", 2),
    ]
    evidence, ids = evidence_of(["c1", "c3"])
    assert [f.text[:10] for f in fi.field_plan("results", evidence, ids, facts)] == [
        "Experiment",
        "On Orbit, ",
        "Zephyr-L h",
    ]
    valued = fi.field_plan("results", evidence, ids, facts, values_first=True)
    assert [f.text[:10] for f in valued] == ["On Orbit, ", "Experiment", "Zephyr-L h"]  # within one importance level
    _, _, plan, _ = sv2.field_prompt(
        "results", QUESTIONS["results"], "Zephyr", "Zephyr", evidence, inventory=facts, ids=ids
    )
    assert plan[0].text.startswith("On Orbit")  # results is a numeric field


def test_a_table_that_holds_a_facts_values_is_part_of_its_provenance():
    prose = {
        "id": "p1",
        "section": "5 Results",
        "page": "p.6",
        "type": "text",
        "role": "results",
        "text": "On Orbit, Zephyr-L reaches 91.4 F1 against 89.3 for Kestrel, a clear margin.",
    }
    evidence, ids = sv2.build_evidence([prose, PASSAGES[3]], [], [])
    facts = [
        fi.InventoryFact("P1", "On Orbit, Zephyr-L reaches 91.4 F1 against 89.3 for Kestrel.", ("results",), "p1", 1)
    ]
    (f,) = fi.field_plan("results", evidence, ids, facts)
    assert (f.eid, f.also) == ("E1", ("E2",))
    cited_to_table = ["On Orbit, Zephyr-L reaches 91.4 F1 while Kestrel reaches 89.3 [E2]."]
    assert fp.check_fact(f, cited_to_table).status == "written"


def test_the_extraction_prompt_asks_for_one_metric_per_table_fact():
    prompt = fi.extraction_prompt("Zephyr", QUESTIONS, fi.batches(PASSAGES, 10**6)[0])
    assert "one metric" in prompt and "whole row" in prompt


def test_a_fact_that_names_the_table_and_takes_its_words_from_the_text_is_kept(tmp_path):
    llm = StubLLM(
        {
            "ExtractedFacts": reply(
                fact(
                    "In the arena evaluation, Zephyr-L attains the highest pairwise winning rate of 17.0% among all "
                    "baselines.",
                    "t2",
                    ["results"],
                )
            )
        }
    )
    inv = fi.extract(
        SPLIT, llm, QUESTIONS, title="Zephyr", unsupported=sv2.unsupported_numbers, cache_dir=tmp_path / "c"
    )
    (kept,) = inv["facts"]
    assert kept.chunk_id == "t2" and not kept.resourced and inv["rejected"] == []


def test_with_paper_facts_the_prompt_asks_for_the_facts_first():
    facts = [
        fi.InventoryFact("P1", "On Orbit, Zephyr-L reaches 91.4 F1 against 89.3 for Kestrel.", ("results",), "c3", 1)
    ]
    evidence, ids = evidence_of(["c1", "c3"])
    user, *_ = sv2.field_prompt("results", QUESTIONS["results"], "Zephyr", "Zephyr", evidence, inventory=facts, ids=ids)
    assert sv2.FACTS_FIRST in user
    plain, *_ = sv2.field_prompt("results", QUESTIONS["results"], "Zephyr", "Zephyr", evidence)
    assert sv2.FACTS_FIRST not in plain


def test_a_rewrite_that_states_the_paper_facts_replaces_a_draft_of_other_values(tmp_path):
    """The first draft lists sizes the plan does not ask for and fills the limit. The recovery call states both
    required facts. Values outside a plan of verified paper facts are not protected, so the rewrite is kept."""
    facts = primary_in(inventory(tmp_path), "comparisons")
    evidence, ids = evidence_of(["c1", "c3", "c6"])
    filler = " ".join(
        f"Zephyr-L has 65 million parameters and 24 layers, which the authors describe at length as the main size "
        f"of the encoder in part {i} of the method section together with its gate, keys, pooled values and sigmoid "
        f"weights [E1]."
        for i in range(1, 6)
    )
    rewrite = (
        "On Orbit, Zephyr-L reaches 91.4 F1 while Kestrel reaches 89.3 [E2]. Without the gate, Zephyr-L drops to "
        "87.2 F1 on Orbit [E3]."
    )
    llm = StubLLM({"text": [filler, rewrite]})
    out, info = sv2.answer_field(
        "comparisons",
        QUESTIONS["comparisons"],
        "Zephyr",
        "Zephyr",
        evidence,
        llm,
        verify=False,
        inventory=facts,
        ids=ids,
    )
    assert info["fact_rewrite"]["accepted"] and info["fact_rewrite"]["required_written"] == [0, 2]
    assert "91.4" in out and "87.2" in out and "65 million" not in out


# ── Found by the review of PR 141 (2026-11-17) ──────────────────────────────
def test_a_wrong_small_count_is_not_verified():
    source = "The base model uses N = 8 layers, with hidden size 512 and a learning rate of 0.0003."
    wrong = "The base model uses N = 6 layers, with hidden size 512 and a learning rate of 0.0003."
    assert fi.verify(wrong, source, source, sv2.unsupported_numbers).startswith("number")
    assert fi.verify(source, source, source, sv2.unsupported_numbers) == ""


def test_a_small_count_the_passage_writes_as_a_word_is_verified():
    source = "The encoder is composed of a stack of six identical layers with two sub-layers each."
    assert fi.verify("The encoder is a stack of 6 identical layers.", source, source, sv2.unsupported_numbers) == ""
    assert fi.verify(
        "The encoder is a stack of 4 identical layers.", source, source, sv2.unsupported_numbers
    ).startswith("number")


def test_a_fact_with_no_content_words_is_rejected():
    assert fi.verify(
        "It is so.", "An unrelated passage about gated encoders.", PAPER, sv2.unsupported_numbers
    ).startswith("passage")
    assert fp.claim_hits(fp.paper_claim("It is on."), "Zephyr-L reaches 91.4 F1 on Orbit [E1].") == []


@pytest.mark.parametrize(
    "text, values",
    [
        ("The score drops by -0.5 and spans 85-90 points.", {"0.5", "85", "90"}),  # a minus sign, a range's end
        ("The score changes by \u22120.5 over the 85\u201390 range.", {"0.5", "85", "90"}),  # typographic forms
        ("After step 100,000 the loss is 0.3.", {"100000", "0.3"}),  # a step count is a value
        ("Step 2 selects the top 5 candidates.", {"5"}),  # a numbered step is a pointer
        ("Sections 5 and 6 report 4.2 BLEU.", {"4.2"}),  # every number of a plural pointer
        ("Tables 2, 3 and 4 list 28.4 BLEU.", {"28.4"}),
        ("Table 2 and 3 baselines are compared.", {"3"}),  # a singular pointer takes one number
        ("GPT-2, ImageNet-21k, top-1 and Wan2.2-14B are names.", set()),  # digits inside names stay out
        ("The learning rate decays from 5e-5-3e-5.", {"0.00005", "0.00003"}),
    ],
)
def test_number_values_keeps_signed_and_ranged_values_and_skips_pointers(text, values):
    from decimal import Decimal

    assert fp.number_values(text) == {Decimal(v) for v in values}


def test_an_absurd_exponent_does_not_stop_the_run():
    assert fp.number_values("a learning rate of 1e9999999 and 0.5 dropout") >= set()  # no decimal.Overflow
    assert fi.verify("Zephyr uses 1e9999999 steps.", PASSAGES[2]["text"], PAPER, sv2.unsupported_numbers) != ""


def test_facts_about_different_tables_are_different_facts(tmp_path):
    a = "Table 2 reports the F1 of Zephyr-L on the Orbit corpus."
    assert not fi._same_fact(a, a.replace("Table 2", "Table 3"))
    assert fi._same_fact(a, a)


def test_a_merged_fact_keeps_an_importance_of_one_or_two(tmp_path):
    llm = StubLLM(
        {
            "ExtractedFacts": reply(
                fact("Zephyr-L has 65 million parameters and 24 layers.", "c1", ["architecture"], 2),
                fact("Zephyr-L has 24 layers and 65 million parameters.", "c1", ["training"], 0),
                fact("Without the gate, Zephyr-L drops to 87.2 F1 on Orbit.", "c6", ["comparisons"], -3),
            )
        }
    )
    assert [f.importance for f in extract(llm, tmp_path)["facts"]] == [1, 1]


@pytest.mark.parametrize(
    "answer, sentences",
    [
        ("The model reaches the Max. It then stops [E1].", 2),
        ("The table reports the Std. The mean is 3.2 [E1].", 2),
        ("The value is the max. We then stop [E1].", 2),
        ("Zephyr-L has an Avg. Duration(s) of 234.36 and a Max. Length of 512 [E1]. Kestrel is slower [E2].", 2),
        ("Average Acc. 85.2 is the best [E1].", 1),
    ],
)
def test_a_header_abbreviation_before_a_new_sentence_ends_the_sentence(answer, sentences):
    assert len(sv2._answer_sentences(answer)) == sentences


def test_a_wrong_value_in_exponent_form_is_not_verified():
    source = "We use Adam with a learning rate of 3e-5 and a batch size of 32 for 100,000 steps."
    right = "Adam is used with a learning rate of 3e-5 and a batch size of 32."
    assert fi.verify(right, source, source, sv2.unsupported_numbers) == ""
    assert fi.verify(right.replace("3e-5", "5e-5"), source, source, sv2.unsupported_numbers).startswith("number")


# ── The remaining findings of the PR 141 review ─────────────────────────────
def test_inventory_calls_leave_the_planned_calls_their_attempts(tmp_path):
    llm = StubLLM({"ExtractedFacts": reply(*GOOD)})
    extract(llm, tmp_path, keep=12)
    assert [c["keep"] for c in llm.calls] == [12]


def test_a_batch_refused_by_the_allowance_is_not_asked_again(tmp_path, monkeypatch):
    from llm_client import AttemptReserved

    monkeypatch.setenv(fi.BATCH_ENV, "200")
    n = len(fi.batches(PASSAGES, 200))
    llm = StubLLM({"ExtractedFacts": AttemptReserved("kept for planned calls")})
    inv = extract(llm, tmp_path, keep=12)
    assert len(llm.calls) == n and len(inv["failed_batches"]) == n  # no second pass: the answer would be the same


def test_batches_are_sized_to_the_prompt_allocation(tmp_path, monkeypatch):
    frame = len(fi.extraction_prompt("Zephyr", QUESTIONS, [])) + len(fi.SYSTEM)
    budget = fi.BATCH_MAX_TOKENS + 128 + (frame + 280) // 2  # room for about 250 characters of passages
    llm = StubLLM({"ExtractedFacts": reply(*GOOD)})
    inv = extract(llm, tmp_path, prompt_tokens=budget)
    assert len(llm.calls) > 1  # the 20,000-character default would have been one call
    for call in llm.calls:
        assert (len(call["prompt"].encode()) + len(call["system"].encode())) // 2 + 128 + fi.BATCH_MAX_TOKENS <= budget
    assert inv["facts"]


def test_an_allocation_with_no_room_for_a_batch_skips_the_inventory(tmp_path):
    llm = StubLLM({"ExtractedFacts": reply(*GOOD)})
    inv = extract(llm, tmp_path, prompt_tokens=fi.BATCH_MAX_TOKENS)
    assert llm.calls == [] and inv["facts"] == [] and "allocation" in inv["skipped"]


def test_a_cache_that_cannot_be_written_does_not_stop_the_run(tmp_path):
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("x")
    inv = fi.extract(
        PASSAGES,
        StubLLM({"ExtractedFacts": reply(*GOOD)}),
        QUESTIONS,
        title="Zephyr",
        unsupported=sv2.unsupported_numbers,
        cache_dir=blocker / "cache",
    )
    assert len(inv["facts"]) == 4 and not inv["cached"]


def test_the_cache_key_covers_the_page_and_the_call_settings(monkeypatch):
    def key(passages=PASSAGES):
        return fi._key(passages, QUESTIONS, "Zephyr", ["stub:model"], 20000)

    base = key()
    assert key([dict(p, page="p.99") if p["id"] == "c1" else p for p in PASSAGES]) != base
    monkeypatch.setattr(fi, "FACTS_PER_PASSAGE", fi.FACTS_PER_PASSAGE + 1)
    assert key() != base
    monkeypatch.undo()
    monkeypatch.setattr(fi, "BATCH_MAX_TOKENS", fi.BATCH_MAX_TOKENS + 1)
    assert key() != base


def test_an_empty_reply_is_asked_once_more(tmp_path):
    llm = StubLLM({"ExtractedFacts": [reply(), reply(*GOOD)]})
    inv = extract(llm, tmp_path)
    assert len(llm.calls) == 2 and len(inv["facts"]) == 4 and inv["failed_batches"] == []
    twice = StubLLM({"ExtractedFacts": reply()})
    inv = extract(twice, tmp_path / "other")
    assert len(twice.calls) == 2 and inv["facts"] == [] and inv["failed_batches"] == []  # empty twice: accepted


def test_a_fact_longer_than_the_limit_is_rejected_not_cut(tmp_path):
    long = "Zephyr-L has 65 million parameters and 24 layers, " + "and the gate pools the keys, " * 20 + "in all."
    assert len(long) > fi.MAX_FACT_CHARS
    inv = extract(StubLLM({"ExtractedFacts": reply(fact(long, "c1", ["architecture"]), GOOD[1])}), tmp_path)
    assert [f.chunk_id for f in inv["facts"]] == ["c2"]
    assert inv["rejected"][0]["reason"].startswith("length")


def test_trimming_a_prompt_keeps_the_passages_the_fields_facts_come_from(tmp_path):
    from summary_policy import EvidencePolicy

    inventory = extract(StubLLM({"ExtractedFacts": reply(*GOOD)}), tmp_path)["facts"]
    filler = "The gate is discussed at length in this passage about pooling keys. " * 12
    chunks = [
        {"id": "x1", "text": filler, "section": "3 Method", "page": "p.3", "type": "text"},
        {
            "id": "c1",
            "text": PASSAGES[1]["text"] + " " + filler * 2,
            "section": "3 Method",
            "page": "p.3",
            "type": "text",
        },
        {"id": "x2", "text": filler, "section": "3 Method", "page": "p.4", "type": "text"},
    ]

    def fits(kept: list[dict]) -> int:
        evidence, ids = sv2.build_evidence(kept, [], [])
        prompt, system, _, _ = sv2.field_prompt(
            "architecture", QUESTIONS["architecture"], "Zephyr", "Zephyr", evidence, inventory=inventory, ids=ids
        )
        return (len((prompt + system).encode()) // 2) + 128 + sv2.POLICY_WRITER_TOKENS

    # an allocation that holds the fact's source passage alone, but not all three passages
    total = fits([chunks[1]]) + 100
    assert fits(chunks) > total
    policy = EvidencePolicy("gemini", ("stub:model",), total, total, 14, 0, repair_reserve=0)
    kept, _, _, record = sv2.budget_field(
        "architecture", QUESTIONS["architecture"], "Zephyr", "Zephyr", chunks, [], [], policy, inventory=inventory
    )
    assert "c1" in [c["id"] for c in kept]  # the largest passage, and the one the field's fact is in
    assert {e["id"] for e in record["excluded"]} <= {"x1", "x2"}


# ── Step 2.1: one primary field, charts with read values ─────────────────
def test_a_fact_is_required_in_its_first_field_and_optional_in_its_second(tmp_path):
    """A fact required in two fields was written in both (6 to 11 repeated sentences per summary). Its second
    field keeps it as optional, because dropping it there lost reference facts (46 against 65 offline)."""
    facts = inventory(tmp_path)  # c3's fact names results, then comparisons
    evidence, ids = evidence_of(["c1", "c3", "c6"])
    comparisons = fi.field_plan("comparisons", evidence, ids, facts)
    assert [(f.eid, f.priority) for f in comparisons] == [("E3", "required"), ("E2", "optional")]
    results = fi.field_plan("results", evidence, ids, facts)
    assert [(f.eid, f.priority) for f in results] == [("E2", "required")]


CHART = {
    "id": "f1",
    "section": "5 Results",
    "page": "p.6",
    "type": "picture",
    "role": "body",
    "text": (
        "Figure 3: Accuracy against model size.\n[RESULT_CHART] The chart shows Zephyr-L far ahead of every "
        "baseline, with a sharp rise at the largest size.\nValues shown: Zephyr-L (1B) — Accuracy: 93.1%; "
        "Kestrel (1B) — Accuracy: 88.0%.\n[KV: Zephyr-L (1B)|Accuracy|1B=93.1%, Kestrel (1B)|Accuracy|1B=88.0%]"
    ),
}
PICTURE = {**CHART, "id": "f2", "text": "Figure 1: Overview.\n[ARCHITECTURE_DIAGRAM] Zephyr routes tokens."}


def test_a_chart_with_read_values_is_a_passage_and_a_plain_picture_is_not():
    groups = fi.batches([PASSAGES[0], CHART, PICTURE], 10**6)
    assert [p["id"] for g in groups for p in g] == [PASSAGES[0]["id"], "f1"]
    assert fi._render(CHART).startswith("[f1] figure (5 Results, p.6)")
    checkable = fi._checkable(CHART)
    assert "Figure 3" in checkable and "93.1%" in checkable and "sharp rise" not in checkable
    assert "Overview" in fi.paper_text([PICTURE]) and "routes" not in fi.paper_text([PICTURE])


def test_a_chart_fact_needs_a_read_value_and_the_papers_own_names(tmp_path):
    good = fact("Zephyr-L (1B) reaches 93.1% accuracy against 88.0% for Kestrel (1B).", "f1", ["results"])
    vague = fact("Zephyr-L rises sharply at the largest size.", "f1", ["results"])  # the description only
    valueless = fact("Figure 3 compares the accuracy of Zephyr-L and Kestrel against model size.", "f1", ["results"])
    out = fi.extract(
        [*PASSAGES, CHART],
        StubLLM({"ExtractedFacts": reply(good, vague, valueless)}),
        QUESTIONS,
        unsupported=sv2.unsupported_numbers,
        cache_dir=tmp_path / "cache",
    )
    assert [f.text for f in out["facts"]] == [good.text]
    assert [(r["text"], r["reason"].split(":")[0]) for r in out["rejected"]] == [
        (vague.text, "passage"),
        (valueless.text, "figure"),
    ]


def test_a_chart_fact_is_planned_only_while_its_figure_item_shows_the_values():
    chart_fact = fi.InventoryFact("P1", "Zephyr-L (1B) reaches 93.1% accuracy.", ("results",), "f1", 1)
    evidence, ids = sv2.build_evidence([], [{**CHART, "text": CHART["text"]}], [])
    assert [f.eid for f in fi.field_plan("results", evidence, ids, [chart_fact])] == ["E1"]
    cut, ids = sv2.build_evidence([], [{**CHART, "text": CHART["text"][:120]}], [])  # values past the cut
    assert fi.field_plan("results", cut, ids, [chart_fact]) == []


ARENA = (
    "Table 2: Arena winning rate of generated against human-made videos.\n"
    "Columns: Method | Arena↑ | Avg. Duration(s)\n"
    "HumanMade — Arena↑: 50.0%; Avg. Duration(s): 300.1\n"
    "Veo3 — Arena↑: 1.2%; Avg. Duration(s): 8.0"
)
ARENA_REST = "Table 2: Arena winning rate of generated against human-made videos.\nPaperTalk — Arena↑: 17.0%; Avg. Duration(s): 234.4"
SPLIT_TABLE = [
    {"id": "t1", "type": "table", "text": ARENA},
    {"id": "t2", "type": "table", "text": ARENA_REST},  # the same table, split over two passages
]


def test_a_fact_that_claims_to_beat_a_better_row_it_names_is_a_false_relation():
    # Paper2Video P66 (2026-11-17): values, names and words all in the paper, the comparison false
    p66 = "PaperTalk attains the highest winning rate of 17.0% compared to human-made videos and baselines."
    assert fi.relation_issue(p66, SPLIT_TABLE[1], SPLIT_TABLE) == (
        "relation: HumanMade has 50.0% on Arena↑, better than 17.0%"
    )
    assert fi.relation_issue("PaperTalk reaches 17.0%, higher than Veo3 at 1.2%.", SPLIT_TABLE[1], SPLIT_TABLE) == ""
    assert fi.relation_issue("PaperTalk outperforms Veo3 with 17.0% on Arena.", SPLIT_TABLE[1], SPLIT_TABLE) == ""
    # no superiority claim, no named row, or no direction in the column: nothing is judged
    assert (
        fi.relation_issue("PaperTalk reaches 17.0% compared to human-made videos.", SPLIT_TABLE[1], SPLIT_TABLE) == ""
    )
    assert fi.relation_issue("PaperTalk attains the highest winning rate of 17.0%.", SPLIT_TABLE[1], SPLIT_TABLE) == ""
    slow = "PaperTalk is the best with 234.4 seconds compared to HumanMade."
    assert fi.relation_issue(slow, SPLIT_TABLE[1], SPLIT_TABLE) == ""


def test_extract_rejects_a_false_relation(tmp_path):
    p66 = fact(
        "PaperTalk attains the highest Arena winning rate of 17.0% compared to human-made videos.", "t2", ["results"]
    )
    passages = [*PASSAGES, *({**p, "section": "5 Results", "page": "p.7", "role": "body"} for p in SPLIT_TABLE)]
    out = fi.extract(
        passages,
        StubLLM({"ExtractedFacts": reply(p66)}),
        QUESTIONS,
        unsupported=sv2.unsupported_numbers,
        cache_dir=tmp_path / "cache",
    )
    assert out["facts"] == [] and out["rejected"][0]["reason"].startswith("relation: HumanMade")


FREEHAND_COST = (
    "Relative to first-party harnesses, Freehand improves accuracy by +5.1 pp on average while cutting mean per-task "
    "cost by 49% ($3.73 vs. $7.34; -30% to -74% per setting)."
)


@pytest.mark.parametrize(
    ("text", "issue"),
    [
        ("Freehand cuts mean per-task cost by 49% from $3.73 vs. $7.34.", "writes a comparison as a change"),
        (
            "Freehand is cutting the cost from $3.73 to $7.34.",
            "'from $3.73 to $7.34' goes up, but the sentence says it fell",
        ),
        ("Freehand cuts the cost from $3.73 to $7.34.", ""),  # "cuts" may be a noun ("cost cuts from 2 to 5%")
        ("The cost goes from $3.73 down to $7.34.", "goes up, but the sentence says it fell"),
        ("Accuracy rose from 80% to 70%.", "'from 80% to 70%' goes down, but the sentence says it rose"),
        ("Freehand cuts the cost from $7.34 to $3.73.", ""),
        ("Reducing tokens from 1,204 to 256 keeps 97% precision.", ""),  # thousands commas are read
        ("Accuracy rose from 80% to 91% while latency fell from 2.1 s to 1.4 s.", ""),
        ("The model has from 4 to 12 layers.", ""),  # no verb of change: a range, not judged
        ("It improves accuracy from 54.6% to 57.1%.", ""),  # "improve" says nothing of up or down (error rates)
        ("Cost fell from 30% of the budget to $3.", ""),  # other units are not compared
        ("It shows mean cost reductions from 40.0% to 54.2% per benchmark.", ""),  # a range of cuts, not a change
        ("Accuracy drops from 2 to 5 points across tasks.", ""),  # "drops" may be a noun: not judged
        ("Freehand reduces the cost from $3.73 to $7.34.", "goes up, but the sentence says it fell"),
    ],
)
def test_a_change_must_go_the_way_its_words_say(text, issue):
    """Seen on Freehand (2026-12-08): the inventory wrote the paper's "by 49% ($3.73 vs. $7.34)" as "by 49% from
    $3.73 vs. $7.34", and the film read it as a cut "from $3.73 down to $7.34"."""
    found = fi.change_issue(text)
    assert (issue in found and found.startswith("change: ")) if issue else found == ""


def test_a_comparison_written_as_a_change_is_put_back_as_the_comparison():
    garbled = "Freehand cuts mean per-task cost by 49% from $3.73 vs. $7.34 with zero tuning."
    assert fi.repair_change(garbled) == "Freehand cuts mean per-task cost by 49% ($3.73 vs. $7.34) with zero tuning."
    assert fi.repair_change("from 5 pp versus 9 pp") == "(5 pp vs. 9 pp)"
    assert fi.change_issue(fi.repair_change(garbled)) == ""
    assert fi.repair_change("It cuts the cost from $7.34 to $3.73.") == "It cuts the cost from $7.34 to $3.73."


def test_extract_repairs_a_comparison_written_as_a_change_and_rejects_a_change_the_wrong_way(tmp_path):
    passages = [{"id": "r1", "section": "5 Results", "page": "p.6", "type": "text", "role": "results",
                 "text": FREEHAND_COST}]  # fmt: skip
    garbled = fact("Freehand improves accuracy by +5.1 pp while cutting cost by 49% from $3.73 vs. $7.34.", "r1",
                   ["results"])  # fmt: skip
    backwards = fact("Freehand cuts mean per-task cost by 49%, from $3.73 down to $7.34.", "r1", ["results"])
    out = fi.extract(
        passages,
        StubLLM({"ExtractedFacts": reply(garbled, backwards)}),
        QUESTIONS,
        unsupported=sv2.unsupported_numbers,
        cache_dir=tmp_path / "cache",
    )
    assert [f.text for f in out["facts"]] == [
        "Freehand improves accuracy by +5.1 pp while cutting cost by 49% ($3.73 vs. $7.34)."
    ]
    assert [r["reason"] for r in out["rejected"]] == [
        "change: 'from $3.73 down to $7.34' goes up, but the sentence says it fell"
    ]


def test_allocate_claimed_backfills_unclaimed_secondary_facts_without_duplicating_required():
    """Overflowed facts from a capped primary field (e.g. results) backfill empty required slots in their
    secondary field (e.g. comparisons), while facts already required in results stay optional."""
    evidence, ids = evidence_of(["c1", "c3", "c6"])
    facts = [
        fi.InventoryFact("P1", "Zephyr reaches 91.2 accuracy on Orbit.", ("results", "comparisons"), "c3", 1),
        fi.InventoryFact("P2", "Zephyr beats Kestrel by 4.1 points on Orbit.", ("results", "comparisons"), "c3", 1),
        fi.InventoryFact("P3", "Kestrel scores 87.1 accuracy on Orbit.", ("results", "comparisons"), "c6", 1),
    ]
    claimed = fi.allocate_claimed(
        {"results": (evidence, ids), "comparisons": (evidence, ids)},
        facts,
        caps={"results": 1, "comparisons": 2},
        numeric_fields={"results", "comparisons"},
    )
    res_plan = fi.field_plan(
        "results", evidence, ids, facts, max_required=1, values_first=True, claimed=claimed["results"]
    )
    cmp_plan = fi.field_plan(
        "comparisons", evidence, ids, facts, max_required=2, values_first=True, claimed=claimed["comparisons"]
    )
    assert [(f.text, f.priority) for f in res_plan if f.priority == "required"] == [(facts[0].text, "required")]
    # P1 was required in results so it stays optional in comparisons; P2 and P3 were overflowed so comparisons claims them
    assert [(f.text, f.priority) for f in cmp_plan if f.priority == "required"] == [
        (facts[1].text, "required"),
        (facts[2].text, "required"),
    ]
    assert [f.text for f in cmp_plan if f.priority == "optional"] == [facts[0].text]
