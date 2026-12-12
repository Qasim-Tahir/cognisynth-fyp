"""
evidence_conflicts (FYP-40): table-versus-figure numeric conflicts in the summary evidence.
A minimal Fox-style fixture, the recorded run's real chart and table, and the cases that must NOT
conflict (other settings, approximate readings, other metrics). No model, no Neo4j.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

import evidence_conflicts as ec
import summarize_v2 as sv2
from doc_utils import UNVERIFIED_MARK
from tests.fixtures.fakes import FakeModels, StubLLM, neo4j_mock

TABLE = (
    "Table 2: Compression on a benchmark\n"
    "Columns: Text Tokens | Vision Tokens =64 / Precision | Vision Tokens =64 / Compression"
    " | Vision Tokens=100 / Precision | Pages\n"
    "900-1000 — Vision Tokens =64 / Precision: 85.9%; Vision Tokens =64 / Compression: 15.1×;"
    " Vision Tokens=100 / Precision: 96.8%; Pages: 14\n"
    "1000-1100 — Vision Tokens =64 / Precision: 79.3%; Vision Tokens =64 / Compression: 16.5×;"
    " Vision Tokens=100 / Precision: 91.5%; Pages: 11"
)


def chart(*pairs: str) -> str:
    return "[RESULT_CHART] Two plots.\nValues shown: " + "; ".join(pairs) + "."


P64_900 = "64 vis toks(left) — Precision on 900-1000: {}"
P100_900 = "100 vis toks(left) — Precision on 900-1000: {}"
C64_900 = "64 vis toks(right) — Compression on 900-1000: {}"


def run(text: str, table: str = TABLE) -> tuple[str, list[dict]]:
    tables = ec.build_table_index([{"id": "chunk_T", "text": table}])
    figs, recs = ec.reconcile_figures([{"id": "chunk_F", "text": text}], tables)
    return figs[0]["text"], recs


# ─────────────────────────────────────────────
# The Fox-style conflict
# ─────────────────────────────────────────────
def test_chart_value_that_disagrees_with_the_parsed_table_is_replaced_and_recorded():
    text, recs = run(chart(P64_900.format("85.8%")))
    assert "85.8" not in text and "85.9% (Table 2; the chart reading differs and is not used)" in text
    assert len(recs) == 1
    r = recs[0]
    assert r["status"] == "table_preferred" and r["metric"] == "Precision" and r["dataset"] == "900-1000"
    assert r["figure"] == {"id": "chunk_F", "value": "85.8%"}  # diagnostics keep both values and sources
    assert [(t["id"], t["label"], t["row"], t["column"], t["value"], t["reliable"]) for t in r["tables"]] == [
        ("chunk_T", "Table 2", "900-1000", "Vision Tokens =64 / Precision", "85.9%", True)
    ]


def test_the_figure_estimate_can_no_longer_be_stated_as_a_supported_number():
    text, _ = run(chart(P64_900.format("85.8%")))
    ev = sv2.build_evidence([], [{"id": "f", "text": text, "section": "s", "page": "p.1", "type": "RESULT_CHART"}], [])[
        0
    ]
    assert sv2.unsupported_numbers("Precision is 85.8% [E1].", ev) == ["85.8"]
    assert sv2.unsupported_numbers("Precision is 85.9% [E1].", ev) == []


def test_agreeing_values_leave_the_figure_untouched():
    text = chart(P64_900.format("85.9%"), P100_900.format("96.8%"), C64_900.format("15.1"))
    out, recs = run(text)
    assert out == text and recs == []


def test_figures_without_a_conflict_are_returned_as_the_same_objects():
    fig = {"id": "f", "text": chart(P64_900.format("85.9%"))}
    out, _ = ec.reconcile_figures([fig], ec.build_table_index([{"id": "t", "text": TABLE}]))
    assert out[0] is fig


# ─────────────────────────────────────────────
# No false conflicts
# ─────────────────────────────────────────────
def test_a_setting_the_table_does_not_have_is_not_a_conflict():
    text = chart("200 vis toks(left) — Precision on 900-1000: 99.0%", "64 vis toks(left) — Precision on 800-900: 70.0%")
    out, recs = run(text)
    assert recs == [] and out == text


def test_each_series_is_compared_with_its_own_column():
    # 100-token series: 96.8 in its own column agrees; 85.9 (the 64-token value) would be a conflict
    assert run(chart(P100_900.format("96.8%")))[1] == []
    assert [r["tables"][0]["column"] for r in run(chart(P100_900.format("85.9%")))[1]] == [
        "Vision Tokens=100 / Precision"
    ]


def test_a_different_metric_is_not_compared():
    assert run(chart("64 vis toks(left) — Recall on 900-1000: 70.0%"))[1] == []


@pytest.mark.parametrize(
    ("fig", "table", "conflict"),
    [
        ("~86%", "85.9%", False),
        ("about 86", "85.9%", False),
        ("86%", "85.9%", False),  # rounding at the figure's precision
        ("≈85.8%", "85.9%", False),  # approximate and within 5 %
        ("85.8%", "85.9%", True),
        ("85.8", "85.9%", True),  # unit dropped by the chart reader
        ("~70%", "85.9%", True),  # approximate, but far off
        ("85.9%", "85.90%", False),
        ("15.1", "15.1×", False),
        ("15.1×", "85.9%", False),  # a multiplier is not a percentage
        ("n/a", "85.9%", False),
    ],
)
def test_values_conflict(fig, table, conflict):
    assert ec.values_conflict(fig, table) is conflict


def test_an_approximate_chart_reading_is_kept_as_is():
    text = chart(P64_900.format("~86%"))
    out, recs = run(text)
    assert out == text and recs == []


# ─────────────────────────────────────────────
# Uncertainty is retained, not overwritten
# ─────────────────────────────────────────────
MERGED = TABLE.replace("Pages: 14", "Pages: 14 15")  # two numbers in one cell: columns were merged


def test_an_unreliable_table_does_not_overwrite_the_figure():
    text, recs = run(chart(P64_900.format("85.8%")), MERGED)
    assert recs[0]["status"] == "uncertain" and recs[0]["tables"][0]["reliable"] is False
    assert "85.8%" in text and "disagrees with Table 2" in text and "uncertain" in text


def test_matching_cells_that_disagree_with_each_other_stay_uncertain():
    two = TABLE + "\n900-1000 — Vision Tokens =64 / Precision: 86.4%"
    text, recs = run(chart(P64_900.format("85.8%")), two)
    assert recs[0]["status"] == "uncertain" and len(recs[0]["tables"]) == 2
    assert "85.8%" in text and "85.9%" in text and "86.4%" in text


def test_a_figure_that_agrees_with_one_matching_cell_is_not_a_conflict():
    two = TABLE + "\n900-1000 — Vision Tokens =64 / Precision: 85.8%"
    out, recs = run(chart(P64_900.format("85.8%")), two)
    assert recs == [] and "85.8%" in out


def test_partial_identity_is_reported_but_never_rewritten():
    # the table row/column cannot be tied to the chart series: only the metric and the row agree
    table = "Table 5: Other\nColumns: Setting | Left / Precision\n900-1000 — Left / Precision: 80.1%"
    text = chart("DeepEncoder — Precision on 900-1000: 70.0%")
    out, recs = run(text, table)
    assert out == text
    assert [r["status"] for r in recs] == ["possible"] and recs[0]["tables"][0]["value"] == "80.1%"


# ─────────────────────────────────────────────
# Parsing
# ─────────────────────────────────────────────
def test_figure_facts_parse_and_ignore_non_numeric_pairs():
    facts = ec.parse_figure_facts(chart(P64_900.format("85.8%"), "Legend — Series: none", "A — Loss: 0.5"))
    assert [(f.entity, f.metric, f.dataset, f.value) for f in facts] == [
        ("64 vis toks(left)", "Precision", "900-1000", "85.8%"),
        ("A", "Loss", "", "0.5"),
    ]
    text = chart(P64_900.format("85.8%"))
    f = facts[0]
    assert text[f.span[0] : f.span[1]] == "85.8%"
    assert ec.parse_figure_facts("an architecture diagram") == [] and ec.parse_figure_facts("") == []


def test_table_facts_carry_label_row_header_path_and_reliability():
    facts = ec.parse_table_facts("c", TABLE)
    t = facts[0]
    assert (t.label, t.row, t.column, t.metric, t.value) == (
        "Table 2",
        "900-1000",
        "Vision Tokens =64 / Precision",
        "Precision",
        "85.9%",
    )
    assert t.terms == ["900-1000", "Vision Tokens =64"] and all(f.reliable for f in facts)
    assert ec.parse_table_facts("c", "") == [] and ec.parse_table_facts("c", "plain prose") == []
    sparse = "Table 1: x\nColumns: A | B | C | D | E\nr1 — B: 1.5\nr2 — C: 2.5\nr3 — B: 3.5"
    assert not ec.parse_table_facts("c", sparse)[0].reliable


# ─────────────────────────────────────────────
# The recorded run
# ─────────────────────────────────────────────
REPLAY = json.loads((Path(__file__).parent.parent / "fixtures" / "summary_replay_ocr.json").read_text())


def test_recorded_chart_and_table_expose_exactly_the_known_disagreements():
    rows = REPLAY["corpus_chunks"]
    tables = ec.build_table_index(c for c in rows if c["type"] == "table")
    figs = [{"id": c["id"], "text": c["text"]} for c in rows if c["type"] == "picture"]
    _, recs = ec.reconcile_figures(figs, tables)
    found = {(r["dataset"], r["figure"]["value"], r["tables"][0]["value"], r["status"]) for r in recs}
    assert found == {
        ("900-1000", "85.8%", "85.9%", "table_preferred"),
        ("1100-1200", "76.3%", "76.4%", "table_preferred"),
    }
    assert {r["figure"]["id"] for r in recs} == {"chunk_00003"}


# ─────────────────────────────────────────────
# main(): conflicts in the debug file, labelled by evidence id
# ─────────────────────────────────────────────
def _row(i, text, ctype, ftype=""):
    return {
        "id": f"chunk_{i:05d}",
        "ord": i,
        "text": text,
        "section": "4 Results",
        "path": "4 Results",
        "role": "results",
        "type": ctype,
        "page": 5,
        "pages": [5],
        "ftype": ftype,
        "emb": None,
    }


def test_tag_conflict_evidence_labels_both_sides():
    recs = [
        {
            "figure": {"id": "chunk_F", "value": "1"},
            "tables": [{"id": "chunk_T", "value": "2"}, {"id": "chunk_X", "value": "3"}],
        }
    ]
    out = sv2.tag_conflict_evidence(recs, {"E1": "chunk_T", "E2": "chunk_F", "G1": ["chunk_X"]})
    assert out[0]["figure"]["eid"] == "E2" and [t["eid"] for t in out[0]["tables"]] == ["E1", None]


def test_main_resolves_the_conflict_before_the_writer_and_records_it(monkeypatch, tmp_path):
    import neo4j

    rows = [
        _row(0, "Table 2 is below.", "text"),
        _row(1, TABLE, "table"),
        _row(2, chart(P64_900.format("85.8%")), "picture", "RESULT_CHART"),
    ]
    driver, _ = neo4j_mock(
        lambda q, p: rows if "MATCH (c:Chunk)" in q else [{"t": "Fox"}] if "MATCH (p:Paper)" in q else []
    )
    monkeypatch.setattr(neo4j.GraphDatabase, "driver", lambda *a, **k: driver)
    monkeypatch.setattr(sv2, "Models", lambda use_rerank=True: FakeModels())
    llms = {}

    def make(purpose):
        llms[purpose] = StubLLM(
            {"text": "Precision is 85.8% at 64 tokens [E1][E2].", "RowVerdicts": sv2.RowVerdicts(verdicts=[])}
        )
        return llms[purpose]

    monkeypatch.setattr(sv2, "LLM", make)
    out, dbg = tmp_path / "s.md", tmp_path / "d.json"
    argv = ["summarize_v2.py", "--output", str(out), "--debug-output", str(dbg), "--no-graph", "--field", "results"]
    monkeypatch.setattr(sys, "argv", argv)
    sv2.main()
    ctx = json.loads(dbg.read_text())["field_contexts"]["results"]
    prompt = llms["summarize"].calls[0]["prompt"]
    assert "85.8" not in prompt and "85.9% (Table 2" in prompt  # the writer never saw the chart estimate
    rec = ctx["evidence_conflicts"][0]
    assert rec["status"] == "table_preferred" and rec["figure"]["value"] == "85.8%"
    assert rec["figure"]["eid"] and rec["tables"][0]["value"] == "85.9%"
    # and the writer's repeat of the estimate is caught by the existing number check
    assert ctx["unsupported_kept"] and ctx["answer_with_citations"].count(UNVERIFIED_MARK) >= 1


# ─────────────────────────────────────────────
# Prose versus table (`reconcile_texts`): the Attention paper's §6.1 / Table 2 inconsistency
# ─────────────────────────────────────────────
MT_TABLE = (
    "Table 2: The Transformer achieves better BLEU scores than previous state-of-the-art models on the"
    " English-to-German and English-to-French newstest2014 tests at a fraction of the training cost.\n"
    "Columns: Model | BLEU / EN-DE | BLEU / EN-FR\n"
    "ConvS2S — BLEU / EN-DE: 25.16; BLEU / EN-FR: 40.46\n"
    "ConvS2S Ensemble — BLEU / EN-DE: 26.36; BLEU / EN-FR: 41.29\n"
    "Transformer (base model) — BLEU / EN-DE: 27.3; BLEU / EN-FR: 38.1\n"
    "Transformer (big) — BLEU / EN-DE: 28.4; BLEU / EN-FR: 41.8"
)
SECTION_61 = (
    "On the WMT 2014 English-to-French translation task, our big model achieves a BLEU score of 41.0, "
    "outperforming all of the previously published single models, at less than 1/4 the training cost of the "
    "previous state-of-the-art model."
)
OWN = ("Transformer",)


def text_run(text: str, table: str = MT_TABLE, own=OWN) -> tuple[str, list[dict]]:
    chunks, recs = ec.reconcile_texts(
        [{"id": "prose", "type": "text", "text": text}], ec.table_contexts([{"id": "t2", "text": table}]), own
    )
    return chunks[0]["text"], recs


def test_a_sentence_stating_a_table_result_with_another_number_gets_the_table_value_instead():
    text, (rec,) = text_run(SECTION_61)
    table_value = "41.8 (as in Table 2; the paper's text gives another number here, not used)"
    assert text == SECTION_61.replace("41.0,", table_value + ",")
    assert "41.0" not in text  # not repeated: the number check catches a writer that still states it
    assert rec["status"] == "text_vs_table" and rec["entity"] == "Transformer (big)"
    assert rec["metric"] == "BLEU / EN-FR" and rec["text"]["value"] == "41.0"
    assert SECTION_61[slice(*rec["text"]["span"])] == "41.0"
    assert [(t["id"], t["label"], t["value"], t["reliable"]) for t in rec["tables"]] == [
        ("t2", "Table 2", "41.8", True)
    ]


def test_the_note_replays_exactly_from_the_record():
    text, recs = text_run(SECTION_61)
    assert ec.apply_text_notes(SECTION_61, recs) == text
    assert ec.apply_text_notes(SECTION_61, []) == SECTION_61


@pytest.mark.parametrize(
    "sentence",
    [
        # the same result, the same number
        "On the WMT 2014 English-to-French translation task, our big model achieves a BLEU score of 41.8.",
        "On the WMT 2014 English-to-German task, the Transformer (big) in Table 2 reaches a BLEU score of 28.4.",
    ],
)
def test_a_sentence_that_agrees_with_the_table_is_untouched(sentence):
    assert text_run(sentence) == (sentence, [])


@pytest.mark.parametrize(
    "sentence",
    [
        # another condition: language direction, year, split, a table that is named, no row named
        "On WMT 2014 French-to-English, our big model achieves a BLEU score of 41.0.",
        "On the WMT 2016 English-to-French task, our big model achieves a BLEU score of 41.0.",
        "On the English-to-French development set, our big model achieves a BLEU score of 41.0.",
        "As Table 3 shows, our big model achieves a BLEU score of 41.0 on English-to-French.",
        "On English-to-French, a big model achieves a BLEU score of 41.0.",
        # several rows: which one the number belongs to is not settled
        "On English-to-French, our big model and ConvS2S reach a BLEU score of 41.0.",
        # not an absolute result: a difference, an approximation, another quantity, a citation, a fraction
        "On English-to-French, our big model improves by 1.0 BLEU over the base model.",
        "On English-to-French, our big model achieves a BLEU score of about 41.",
        "On English-to-French, our big model needs 3.5 days to reach its BLEU score.",
        "On English-to-French, our big model beats a BLEU score reported in [12] by a wide margin.",
        # a percent is never compared with a plain number
        "On English-to-French, our big model achieves a BLEU score of 41%.",
    ],
)
def test_a_sentence_under_other_conditions_or_without_a_stated_result_is_not_compared(sentence):
    assert text_run(sentence) == (sentence, [])


def test_the_proposed_model_is_implied_only_by_our_and_we():
    sentence = "On the WMT 2014 English-to-French task, our big model achieves a BLEU score of 41.0."
    assert text_run(sentence, own=())[1] == []  # without the paper's own model name, "big" names no row
    assert text_run(sentence)[1][0]["entity"] == "Transformer (big)"


def test_the_most_specific_row_is_matched():
    sentence = "On English-to-French, the ConvS2S Ensemble reaches a BLEU score of 41.0."
    (rec,) = text_run(sentence)[1]
    assert rec["entity"] == "ConvS2S Ensemble" and rec["tables"][0]["value"] == "41.29"


def test_with_and_without_are_different_rows():
    table = "Table 5: Ablation\nColumns: Model | Accuracy\nU-Net (With Augmentation) — Accuracy: 92.50"
    sentence = "The U-Net model without augmentation reaches an accuracy of 91.49."
    assert text_run(sentence, table, own=()) == (sentence, [])


def test_an_unreliable_table_is_recorded_but_the_text_is_untouched():
    table = MT_TABLE + "\nMoE — BLEU / EN-DE: 26.03 40.56"  # a merged cell: the parse went wrong
    text, (rec,) = text_run(SECTION_61, table)
    assert text == SECTION_61 and rec["status"] == "text_possible" and rec["text"]["replacement"] == ""


def test_reconcile_texts_leaves_tables_and_unchanged_chunks_as_the_same_objects():
    table_chunk = {"id": "t2", "type": "table", "text": MT_TABLE}
    plain = {"id": "p", "type": "text", "text": "We train on eight GPUs."}
    out, recs = ec.reconcile_texts([table_chunk, plain], ec.table_contexts([table_chunk]), OWN)
    assert out[0] is table_chunk and out[1] is plain and recs == []


def test_tag_conflict_evidence_labels_the_text_side():
    recs = [{"text": {"id": "prose", "value": "41.0"}, "tables": [{"id": "t2", "value": "41.8"}]}]
    out = sv2.tag_conflict_evidence(recs, {"E1": "prose"})
    assert out[0]["text"]["eid"] == "E1" and out[0]["tables"][0]["eid"] is None


@pytest.mark.parametrize("disabled", [False, True])
def test_main_gives_the_writer_the_table_value_and_catches_the_text_value(monkeypatch, tmp_path, disabled):
    import neo4j

    prose = "On the WMT 2014 English-to-French task, the Transformer (big) achieves a BLEU score of 41.0."
    rows = [_row(0, prose, "text"), _row(1, MT_TABLE, "table")]
    driver, _ = neo4j_mock(
        lambda q, p: rows if "MATCH (c:Chunk)" in q else [{"t": "Attention"}] if "MATCH (p:Paper)" in q else []
    )
    monkeypatch.setattr(neo4j.GraphDatabase, "driver", lambda *a, **k: driver)
    monkeypatch.setattr(sv2, "Models", lambda use_rerank=True: FakeModels())
    llms = {}

    def make(purpose):
        llms[purpose] = StubLLM(
            {"text": "The big model scores 41.0 BLEU [E1].", "RowVerdicts": sv2.RowVerdicts(verdicts=[])}
        )
        return llms[purpose]

    monkeypatch.setattr(sv2, "LLM", make)
    out, dbg = tmp_path / "s.md", tmp_path / "d.json"
    argv = ["summarize_v2.py", "--output", str(out), "--debug-output", str(dbg), "--no-graph", "--field", "results"]
    monkeypatch.setattr(sys, "argv", argv + (["--no-text-conflicts"] if disabled else []))
    sv2.main()
    ctx = json.loads(dbg.read_text())["field_contexts"]["results"]
    prompt = llms["summarize"].calls[0]["prompt"]
    texts = [r for r in ctx["evidence_conflicts"] if "text" in r]
    if disabled:
        assert "41.0" in prompt and "(as in Table 2" not in prompt and texts == []
        return
    assert "41.8 (as in Table 2; the paper's text gives another number here, not used)" in prompt
    assert "41.0" not in prompt  # the writer never sees the text's number
    assert ctx["unsupported_kept"] and ctx["answer_with_citations"].count(UNVERIFIED_MARK) >= 1  # its repeat is caught
    (rec,) = texts
    assert rec["status"] == "text_vs_table" and rec["text"]["eid"] and rec["tables"][0]["eid"]
    chunk = next(c for c in ctx["chunks"] if c["id"] == "chunk_00000")
    assert ec.apply_text_notes(prose, texts) == chunk["text"]  # the debug file holds what the writer saw
