"""
export_pptx: summary parsing, citation stripping, bullet budgeting, figure selection, and
a full deck built from a synthetic run directory (python-pptx, no LLM, no network).
"""

from __future__ import annotations

import json

import pytest
from PIL import Image
from pptx import Presentation
from pptx.util import Pt

import export_pptx as ex
from tests.unit.test_results_table import GRAPH

SUMMARY = """# Paper Summary

## At a Glance

**Core Claim:** Attention alone is enough for translation [E1].
**Key Method:** The Transformer stacks self-attention layers [​E2][​G1].
**Best Result:** 28.4 BLEU on WMT 2014 English-to-German (E3).
**Why It Matters:** Training is far cheaper.

---

## Field-by-Field Breakdown

### Abstract
Not shown on a slide.

### Problem
Recurrent models are slow to train [E1]. They process tokens one at a time, e.g. word by word.

### Architecture
The model has an encoder and a decoder [E2]. Each has six layers.

### Results
The big model reaches 28.4 BLEU [E3][E4]. It beats every ensemble.

### Comparisons
Error: could not generate answer.
"""


def run_dir(tmp_path, with_figures=True):
    (tmp_path / "attention.graph.json").write_text(json.dumps(GRAPH))
    (tmp_path / "attention.tables.json").write_text(
        json.dumps({"#/tables/0": {"label": "Table 2", "caption": "Table 2: BLEU scores.", "pages": [8]}})
    )
    summary = tmp_path / "paper_summary.md"
    summary.write_text(SUMMARY)
    if with_figures:
        pics = tmp_path / "pictures" / "attention"
        pics.mkdir(parents=True)
        figs = {
            "#/pictures/0": {
                "type": "ARCHITECTURE_DIAGRAM",
                "caption": "Figure 1: The Transformer - model architecture.",
                "pages": [3],
            },
            "#/pictures/1": {"type": "ARCHITECTURE_DIAGRAM", "caption": "", "pages": [4]},  # uncaptioned part
            "#/pictures/2": {"type": "RESULT_CHART", "caption": "Figure 5: BLEU over training.", "pages": [9]},
            "#/pictures/3": {"type": "OTHER", "skipped": "banner/logo"},
            "#/pictures/4": {"type": "RESULT_CHART", "caption": "Figure 6: Copy.", "duplicate_of": "#/pictures/2"},
        }
        for i, ref in enumerate(figs):
            Image.new("RGB", (400, 200), "gray").save(pics / f"pic_{i + 1}_{ref.replace('/', '_')}.png")
        (tmp_path / "attention.figures.json").write_text(json.dumps(figs))
    return summary


def test_parse_summary_reads_glance_and_fields():
    glance, fields = ex.parse_summary(SUMMARY)
    assert list(glance) == list(ex.GLANCE_KEYS)
    assert glance["Key Method"] == "The Transformer stacks self-attention layers."
    assert glance["Best Result"] == "28.4 BLEU on WMT 2014 English-to-German."
    assert fields["problem"].startswith("Recurrent models are slow to train.")
    assert "at a glance" not in fields and "field-by-field breakdown" not in fields


def test_parse_summary_no_synth_layout():
    _, fields = ex.parse_summary("# Paper Summary — Field Answers\n\n## Results\nIt wins [E1].\n\n## Training\nAdam.\n")
    assert fields == {"results": "It wins.", "training": "Adam."}


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("a [​E5][​E6] b", "a b"),
        ("x (E1).", "x."),
        ("y [ E3 ][ G1 ], z", "y, z"),
        ("w [Ref: chunk_00012] [Ref: chunk_00031].", "w."),
        ("q 【E1†L3】 r", "q r"),
        ("keeps (Table 3), Fox [21] and (E)", "keeps (Table 3), Fox [21] and (E)"),
    ],
)
def test_strip_citations(raw, clean):
    assert ex.strip_citations(raw) == clean


def test_sentences_survive_abbreviations_and_decimals():
    assert ex.split_sentences("It uses e.g. Adam with lr 0.5. Then it stops. Fig. 3 shows it.") == [
        "It uses e.g. Adam with lr 0.5.",
        "Then it stops.",
        "Fig. 3 shows it.",
    ]


def test_bullets_keep_whole_sentences_within_the_budget(monkeypatch):
    monkeypatch.setattr(ex, "BULLET_BUDGET", 60)
    text = "First sentence is here. " + "Second one is longer than the rest of them all. " + "Third."
    assert ex.bullets_for(text) == ["First sentence is here."]
    long = "word " * 200
    (only,) = ex.bullets_for(long)  # one over-long sentence is cut, not dropped
    assert only.endswith("…") and len(only) <= ex.MAX_BULLET_CHARS + 1


def test_figure_label():
    assert ex.figure_label("Figure 3 | The architecture") == "Figure 3"
    assert ex.figure_label("Fig. 12: Samples") == "Figure 12"
    assert ex.figure_label("An unlabelled image") == ""


def test_load_figures_skips_uncaptioned_skipped_and_duplicates(tmp_path):
    run_dir(tmp_path)
    figs = ex.load_figures(tmp_path, "attention")
    assert [f.ref for f in figs] == ["#/pictures/0", "#/pictures/2"]
    assert figs[0].page == 3 and figs[0].image.name == "pic_1_#_pictures_0.png"
    assert ex.load_figures(tmp_path, "other") == []


def test_load_figures_reads_a_saved_runs_flat_pictures_folder(tmp_path):
    run_dir(tmp_path)
    nested = tmp_path / "pictures" / "attention"
    for f in nested.iterdir():
        f.rename(tmp_path / "pictures" / f.name)
    nested.rmdir()
    figs = ex.load_figures(tmp_path, "attention")
    assert [f.ref for f in figs] == ["#/pictures/0", "#/pictures/2"]
    assert figs[0].image == tmp_path / "pictures" / "pic_1_#_pictures_0.png"


def test_slide_rows_put_best_and_primary_first():
    (t2, *_) = ex.build_tables(GRAPH)
    rows = ex.slide_rows(t2, "ByteNet")
    firsts = [r.model for r in rows[:3]]
    assert "ByteNet" in firsts and all(r.best or r.model == "ByteNet" for r in rows[:3])


def test_missing_summary_is_a_clear_error(tmp_path):
    run_dir(tmp_path)
    with pytest.raises(FileNotFoundError, match="summarize_v2"):
        ex.load_inputs(None, tmp_path, tmp_path / "nope.md")


def slide_texts(path):
    out = []
    for slide in Presentation(str(path)).slides:
        texts = [sh.text_frame.text for sh in slide.shapes if sh.has_text_frame and sh.text_frame.text]
        tables = [sh for sh in slide.shapes if sh.has_table]
        pics = [sh for sh in slide.shapes if sh.shape_type == 13]
        heading = [
            sh.text_frame.text
            for sh in slide.shapes
            if sh.has_text_frame and sh.text_frame.text and sh.text_frame.paragraphs[0].font.size in (Pt(30), Pt(40))
        ]
        out.append(
            {
                "text": " | ".join(texts),
                "title": heading[0] if heading else "",
                "tables": tables,
                "pictures": len(pics),
                "notes": slide.notes_slide.notes_text_frame.text if slide.has_notes_slide else "",
            }
        )
    return out


def test_full_deck(tmp_path, monkeypatch):
    summary = run_dir(tmp_path)
    debug = tmp_path / "summary_debug_v2.json"
    debug.write_text(json.dumps({"primary_model": "Transformer (big)"}))
    out = tmp_path / "deck.pptx"
    monkeypatch.setattr(
        "sys.argv",
        [
            "export_pptx.py",
            "--out-dir",
            str(tmp_path),
            "--summary",
            str(summary),
            "--summary-debug",
            str(debug),
            "--output",
            str(out),
        ],
    )
    ex.main()
    slides = slide_texts(out)
    titles = [s["text"] for s in slides]

    assert "Attention Is All You Need" in titles[0]
    assert "At a glance" in titles[1] and "[E" not in titles[1]
    assert not any("Abstract" in t for t in titles)  # covered by At a glance
    assert not any("Comparisons" in t for t in titles)  # an error answer gets no slide
    assert [s["title"] for s in slides] == [
        "Attention Is All You Need",
        "At a glance",
        "Problem",
        "Architecture",
        "Figure 1",
        "Results",
        "Figure 5",
        "Table 2 (p. 8)",
        "Table 3 (p. 8)",
        "About this deck",
    ]
    fig = next(s for s in slides if "Figure 1" in s["text"])
    assert fig["pictures"] == 1 and "licence" in fig["text"]
    table = next(s for s in slides if "Table 2" in s["text"])
    grid = table["tables"][0].table
    assert grid.cell(0, 0).text == "Model" and grid.cell(1, 0).text == "Transformer (big)"
    assert grid.cell(1, 4).text_frame.paragraphs[0].font.bold  # best value is bold
    problem = next(s for s in slides if s["text"].startswith("SUMMARY | Problem"))
    assert problem["notes"].startswith("Recurrent models are slow to train.")


def test_deck_without_figures_or_glance(tmp_path):
    summary = run_dir(tmp_path, with_figures=False)
    summary.write_text("## Results\nIt wins.\n")
    inputs = ex.load_inputs("attention", tmp_path, summary, tmp_path / "absent.json")
    assert inputs.figures == [] and inputs.glance == {} and inputs.primary_model == ""
    deck = ex.build_deck(inputs)
    path = tmp_path / "d.pptx"
    deck.save(path)
    titles = [s["text"] for s in slide_texts(path)]
    assert not any("At a glance" in t for t in titles) and any("Table 2" in t for t in titles)


def test_unverified_marker_survives_the_export_and_is_explained(tmp_path):
    from doc_utils import UNVERIFIED_MARK

    marked = f"The big model reaches 28.4{UNVERIFIED_MARK} BLEU [E3]. It beats every ensemble."
    glance, fields = ex.parse_summary(
        f"## At a Glance\n**Best Result:** 99.1%{UNVERIFIED_MARK} [E1].\n\n### Results\n{marked}\n"
    )
    assert glance["Best Result"] == f"99.1%{UNVERIFIED_MARK}." and f"28.4{UNVERIFIED_MARK} BLEU." in fields["results"]
    # a cut never lands inside the marker: the marker and the number before it go together
    text = "word " * 5 + f"28.4{UNVERIFIED_MARK} tail"
    cut = ex.shorten(text, len(text) - len(" tail") - 5)
    assert "⚠" not in cut and "28.4" not in cut and cut.endswith("…")

    summary = run_dir(tmp_path, with_figures=False)
    summary.write_text(f"## Results\n{marked}\n")
    deck = ex.build_deck(ex.load_inputs("attention", tmp_path, summary, tmp_path / "absent.json"))
    path = tmp_path / "d.pptx"
    deck.save(path)
    slides = slide_texts(path)
    results = next(s for s in slides if "| Results" in s["text"])
    assert f"28.4{UNVERIFIED_MARK}" in results["text"] and f"28.4{UNVERIFIED_MARK}" in results["notes"]
    assert "failed that check even after a rewrite" in slides[-1]["text"]
    # and the note is absent when nothing is marked
    summary.write_text("## Results\nIt wins.\n")
    deck = ex.build_deck(ex.load_inputs("attention", tmp_path, summary, tmp_path / "absent.json"))
    deck.save(path)
    assert "failed that check" not in slide_texts(path)[-1]["text"]
